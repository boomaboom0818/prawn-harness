import Foundation
import Metal
import Darwin

// Isolated Apple Silicon Metal Q4KM v3 correctness, prefill/decode, and K=8/16 speculative verify benchmark.
// Uses hardware simdgroup_half8x8 MMA + fused gemv_q4k_swiglu + 8-warp FlashDecoding GQA.

struct Params {
    var p0: UInt32 = 0
    var p1: UInt32 = 0
    var p2: UInt32 = 0
    var p3: UInt32 = 0
    var f0: Float = 0
    var f1: Float = 0
    var p4: UInt32 = 0
    var p5: UInt32 = 0
}

guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
    fatalError("Metal unavailable")
}
let source = try String(contentsOfFile: "prawn_q4km.metal", encoding: .utf8)
let library = try device.makeLibrary(source: source, options: nil)

func makePipe(_ name: String) throws -> MTLComputePipelineState {
    try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
}

let pGemvQ4  = try makePipe("gemv_q4k")
let pSwiglu  = try makePipe("gemv_q4k_swiglu")
let pGemvQ6  = try makePipe("gemv_q6k")
let pGemmQ4  = try makePipe("gemm_q4k_mma")
let pGemmQ6  = try makePipe("gemm_q6k_mma")
let pNorm    = try makePipe("rmsnorm")
let pSilu    = try makePipe("silu_mul")
let pRope    = try makePipe("rope_and_cache")
let pAttn    = try makePipe("gqa_attention")

print("DEVICE:", device.name, "UNIFIED:", device.hasUnifiedMemory, "REC_MAX_WORKING_SET_MIB:", device.recommendedMaxWorkingSetSize / (1024 * 1024))

func fillQ4K(_ buf: MTLBuffer, rows: Int, cols: Int) {
    let nSb = cols / 256
    let ptr = buf.contents().bindMemory(to: UInt32.self, capacity: rows * nSb * 37)
    var s: UInt32 = 12345
    func rnd() -> UInt32 { s = s &* 1664525 &+ 1013904223; return s }
    for b in 0..<(rows * nSb) {
        let base = b * 37
        for i in 0..<32 { ptr[base + i] = rnd() }
        ptr[base + 32] = 0x20406080
        ptr[base + 33] = 0x30507090
        ptr[base + 34] = 0x10203040
        ptr[base + 35] = 0x18283848
        let dh = Float16(0.015).bitPattern
        let dmh = Float16(0.025).bitPattern
        ptr[base + 36] = UInt32(dh) | (UInt32(dmh) << 16)
    }
}

func fillQ6K(_ buf: MTLBuffer, rows: Int, cols: Int) {
    let nSb = cols / 256
    let ptr = buf.contents().bindMemory(to: UInt32.self, capacity: rows * nSb * 53)
    var s: UInt32 = 67890
    func rnd() -> UInt32 { s = s &* 1664525 &+ 1013904223; return s }
    for b in 0..<(rows * nSb) {
        let base = b * 53
        for i in 0..<48 { ptr[base + i] = rnd() }
        for i in 48..<52 { ptr[base + i] = 0x20304050 }
        ptr[base + 52] = Float(0.0004).bitPattern
    }
}

func u8At(_ w0: UInt32, _ w1: UInt32, _ idx: Int) -> Double {
    let w = idx >= 4 ? w1 : w0
    return Double((w >> ((idx & 3) * 8)) & 0xff)
}

func u8At4(_ s0: UInt32, _ s1: UInt32, _ s2: UInt32, _ s3: UInt32, _ idx: Int) -> Double {
    let w = idx >= 8 ? (idx >= 12 ? s3 : s2) : (idx >= 4 ? s1 : s0)
    return Double((w >> ((idx & 3) * 8)) & 0xff)
}

func verifyQ4K(rows: Int, cols: Int, batch: Int) {
    let nSb = cols / 256
    let wBuf = device.makeBuffer(length: rows * nSb * 37 * 4, options: .storageModeShared)!
    let xBuf = device.makeBuffer(length: batch * cols * 4, options: .storageModeShared)!
    let yBuf = device.makeBuffer(length: batch * rows * 4, options: .storageModeShared)!
    fillQ4K(wBuf, rows: rows, cols: cols)
    let xp = xBuf.contents().bindMemory(to: Float.self, capacity: batch * cols)
    for i in 0..<(batch * cols) { xp[i] = Float((i * 73 % 199) - 99) / 100.0 }

    var prm = Params(p0: UInt32(rows), p1: UInt32(cols), p2: 0, p3: UInt32(batch))
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(batch == 1 ? pGemvQ4 : pGemmQ4)
    enc.setBuffer(wBuf, offset: 0, index: 0)
    enc.setBuffer(xBuf, offset: 0, index: 1)
    enc.setBuffer(yBuf, offset: 0, index: 2)
    enc.setBytes(&prm, length: MemoryLayout<Params>.size, index: 3)
    if batch == 1 {
        enc.dispatchThreadgroups(MTLSize(width: (rows + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else {
        enc.dispatchThreadgroups(MTLSize(width: (rows + 31) / 32, height: (batch + 15) / 16, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()

    let wp = wBuf.contents().bindMemory(to: UInt32.self, capacity: rows * nSb * 37)
    let yp = yBuf.contents().bindMemory(to: Float.self, capacity: batch * rows)
    var maxErr = 0.0, maxMag = 1e-9
    for tok in 0..<batch {
        for r in 0..<rows {
            var acc = 0.0
            for sb in 0..<nSb {
                let blk = (r * nSb + sb) * 37
                let sc0 = wp[blk + 32], sc1 = wp[blk + 33], m0 = wp[blk + 34], m1 = wp[blk + 35]
                let ddm = wp[blk + 36]
                let d = Double(Float(Float16(bitPattern: UInt16(ddm & 0xffff)))) / 255.0
                let dm = Double(Float(Float16(bitPattern: UInt16(ddm >> 16)))) / 255.0
                for c in 0..<4 {
                    let sLo = u8At(sc0, sc1, 2 * c) * d
                    let sHi = u8At(sc0, sc1, 2 * c + 1) * d
                    let mLo = u8At(m0, m1, 2 * c) * dm
                    let mHi = u8At(m0, m1, 2 * c + 1) * dm
                    for w in 0..<8 {
                        let word = wp[blk + c * 8 + w]
                        for k in 0..<4 {
                            let byte = (word >> (k * 8)) & 0xff
                            let xLo = Double(xp[tok * cols + sb * 256 + c * 64 + w * 4 + k])
                            let xHi = Double(xp[tok * cols + sb * 256 + c * 64 + 32 + w * 4 + k])
                            acc += (Double(byte & 15) * sLo - mLo) * xLo + (Double(byte >> 4) * sHi - mHi) * xHi
                        }
                    }
                }
            }
            maxMag = max(maxMag, abs(acc))
            maxErr = max(maxErr, abs(acc - Double(yp[tok * rows + r])))
        }
    }
    let rel = maxErr / maxMag
    let tol = batch == 1 ? 2e-4 : 2e-3
    precondition(rel < tol, "Q4K parity failed: maxErr=\(maxErr) rel=\(rel)")
    print(String(format: "PARITY Q4K rows=%d cols=%d batch=%d max_err=%.3e rel=%.3e", rows, cols, batch, maxErr, rel))
}

func verifyQ6K(rows: Int, cols: Int, batch: Int) {
    let nSb = cols / 256
    let wBuf = device.makeBuffer(length: rows * nSb * 53 * 4, options: .storageModeShared)!
    let xBuf = device.makeBuffer(length: batch * cols * 4, options: .storageModeShared)!
    let yBuf = device.makeBuffer(length: batch * rows * 4, options: .storageModeShared)!
    fillQ6K(wBuf, rows: rows, cols: cols)
    let xp = xBuf.contents().bindMemory(to: Float.self, capacity: batch * cols)
    for i in 0..<(batch * cols) { xp[i] = Float((i * 59 % 199) - 99) / 100.0 }

    var prm = Params(p0: UInt32(rows), p1: UInt32(cols), p2: 0, p3: UInt32(batch))
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(batch == 1 ? pGemvQ6 : pGemmQ6)
    enc.setBuffer(wBuf, offset: 0, index: 0)
    enc.setBuffer(xBuf, offset: 0, index: 1)
    enc.setBuffer(yBuf, offset: 0, index: 2)
    enc.setBytes(&prm, length: MemoryLayout<Params>.size, index: 3)
    if batch == 1 {
        enc.dispatchThreadgroups(MTLSize(width: (rows + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else {
        enc.dispatchThreadgroups(MTLSize(width: (rows + 31) / 32, height: (batch + 15) / 16, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()

    let wp = wBuf.contents().bindMemory(to: UInt32.self, capacity: rows * nSb * 53)
    let yp = yBuf.contents().bindMemory(to: Float.self, capacity: batch * rows)
    var maxErr = 0.0, maxMag = 1e-9
    for tok in 0..<batch {
        for r in 0..<rows {
            var acc = 0.0
            for sb in 0..<nSb {
                let blk = (r * nSb + sb) * 53
                let s0 = wp[blk + 48], s1 = wp[blk + 49], s2 = wp[blk + 50], s3 = wp[blk + 51]
                let d = Double(Float(bitPattern: wp[blk + 52]))
                for c in 0..<4 {
                    let h = c >> 1, cInH = c & 1
                    let shLo = cInH * 4, shHi = shLo + 2
                    for w in 0..<8 {
                        let subHalf = w >> 2
                        let sbLo = h * 8 + cInH * 4 + subHalf
                        let sbHi = sbLo + 2
                        let scLo = u8At4(s0, s1, s2, s3, sbLo) * d
                        let scHi = u8At4(s0, s1, s2, s3, sbHi) * d
                        let ql = wp[blk + c * 8 + w]
                        let qh = wp[blk + 32 + h * 8 + w]
                        for k in 0..<4 {
                            let lb = (ql >> (k * 8)) & 0xff
                            let hb = (qh >> (k * 8)) & 0xff
                            let qLo = Double(Int((lb & 15) | (((hb >> shLo) & 3) << 4)) - 32)
                            let qHi = Double(Int((lb >> 4) | (((hb >> shHi) & 3) << 4)) - 32)
                            let xLo = Double(xp[tok * cols + sb * 256 + c * 64 + w * 4 + k])
                            let xHi = Double(xp[tok * cols + sb * 256 + c * 64 + 32 + w * 4 + k])
                            acc += qLo * scLo * xLo + qHi * scHi * xHi
                        }
                    }
                }
            }
            maxMag = max(maxMag, abs(acc))
            maxErr = max(maxErr, abs(acc - Double(yp[tok * rows + r])))
        }
    }
    let rel = maxErr / maxMag
    let tol = batch == 1 ? 2e-4 : 2e-3
    precondition(rel < tol, "Q6K parity failed: maxErr=\(maxErr) rel=\(rel)")
    print(String(format: "PARITY Q6K rows=%d cols=%d batch=%d max_err=%.3e rel=%.3e", rows, cols, batch, maxErr, rel))
}

verifyQ4K(rows: 64, cols: 2048, batch: 1)
verifyQ4K(rows: 64, cols: 2048, batch: 19)
verifyQ6K(rows: 64, cols: 2048, batch: 1)
verifyQ6K(rows: 64, cols: 2048, batch: 19)

// Full 42-layer MiniCPM5-2B Q4KM Model Benchmark
let L = 42, H = 2048, M = 6144, KV = 256, DIM = 128, HEADS = 16, KV_HEADS = 2, V = 130560, LIMIT = 2048
let MAX_CHUNK = 32

struct LayerBufs {
    let inNorm: MTLBuffer, postNorm: MTLBuffer
    let q: MTLBuffer, qIsQ6: Bool
    let kv: MTLBuffer
    let o: MTLBuffer, oIsQ6: Bool
    let gate: MTLBuffer, up: MTLBuffer
    let down: MTLBuffer, downIsQ6: Bool
    let kvCache: MTLBuffer
}

var totalBytes: UInt64 = 0
func alloc(_ bytes: Int) -> MTLBuffer {
    totalBytes += UInt64(bytes)
    return device.makeBuffer(length: bytes, options: .storageModeShared)!
}

let tAlloc = CFAbsoluteTimeGetCurrent()
var layers: [LayerBufs] = []
for i in 0..<L {
    let edge = (i < 2 || i + 2 >= L)
    let downQ6 = (i < 4 || i + 4 >= L || i % 2 == 0)
    let qB = alloc(H * (H / 256) * (edge ? 53 : 37) * 4)
    let kvB = alloc((2 * KV) * (H / 256) * 53 * 4)
    let oB = alloc(H * (H / 256) * (edge ? 53 : 37) * 4)
    let gB = alloc(M * (H / 256) * 37 * 4)
    let uB = alloc(M * (H / 256) * 37 * 4)
    let dB = alloc(H * (M / 256) * (downQ6 ? 53 : 37) * 4)
    let inN = alloc(H * 4), postN = alloc(H * 4)
    let kvc = alloc(LIMIT * KV * 2 * 2)
    layers.append(LayerBufs(inNorm: inN, postNorm: postN, q: qB, qIsQ6: edge, kv: kvB,
                            o: oB, oIsQ6: edge, gate: gB, up: uB, down: dB, downIsQ6: downQ6, kvCache: kvc))
}
let finalNorm = alloc(H * 4)
let lmHead = alloc(V * (H / 256) * 53 * 4)
let freqs = alloc((DIM / 2) * 4)
let xBuf = alloc(MAX_CHUNK * H * 4)
let yBuf = alloc(MAX_CHUNK * H * 4)
let qBuf = alloc(MAX_CHUNK * H * 4)
let kvBuf = alloc(MAX_CHUNK * 2 * KV * 4)
let attnBuf = alloc(MAX_CHUNK * H * 4)
let gateBuf = alloc(MAX_CHUNK * M * 4)
let upBuf = alloc(MAX_CHUNK * M * 4)
let logitsBuf = alloc(16 * V * 4) // supports up to K=16 full-vocab speculative verification!

func fillOnes(_ buf: MTLBuffer, count: Int) {
    let p = buf.contents().bindMemory(to: Float.self, capacity: count)
    for i in 0..<count { p[i] = 1.0 }
}
for i in 0..<L {
    fillOnes(layers[i].inNorm, count: H)
    fillOnes(layers[i].postNorm, count: H)
    if layers[i].qIsQ6 { fillQ6K(layers[i].q, rows: H, cols: H) } else { fillQ4K(layers[i].q, rows: H, cols: H) }
    fillQ6K(layers[i].kv, rows: 2 * KV, cols: H)
    if layers[i].oIsQ6 { fillQ6K(layers[i].o, rows: H, cols: H) } else { fillQ4K(layers[i].o, rows: H, cols: H) }
    fillQ4K(layers[i].gate, rows: M, cols: H)
    fillQ4K(layers[i].up, rows: M, cols: H)
    if layers[i].downIsQ6 { fillQ6K(layers[i].down, rows: H, cols: M) } else { fillQ4K(layers[i].down, rows: H, cols: M) }
}
fillOnes(finalNorm, count: H)
fillQ6K(lmHead, rows: V, cols: H)
let fp = freqs.contents().bindMemory(to: Float.self, capacity: DIM / 2)
for i in 0..<(DIM / 2) { fp[i] = pow(5000000.0, 2.0 * Float(i) / Float(DIM)) }
let xp0 = xBuf.contents().bindMemory(to: Float.self, capacity: MAX_CHUNK * H)
for i in 0..<(MAX_CHUNK * H) { xp0[i] = 0.05 }

func physFootprintMiB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Double(info.phys_footprint) / (1024.0 * 1024.0) : -1.0
}

print(String(format: "ALLOC_UNIFIED_MIB: %llu PHYS_FOOTPRINT_MIB: %.1f INIT_MS: %d",
             totalBytes / (1024 * 1024), physFootprintMiB(), Int((CFAbsoluteTimeGetCurrent() - tAlloc) * 1000)))

func runChunk(batch: Int, basePos: Int, headCount: Int) {
    // headCount = 0 (prefill interior), 1 (last token), or batch (speculative verify ALL K tokens!)
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    let isDec = (batch == 1)
    let pQ4 = isDec ? pGemvQ4 : pGemmQ4
    let pQ6 = isDec ? pGemvQ6 : pGemmQ6
    let gy = isDec ? 1 : (batch + 15) / 16
    let tg128 = MTLSize(width: 128, height: 1, depth: 1)

    func gx(_ rows: Int) -> Int { isDec ? (rows + 7) / 8 : (rows + 31) / 32 }

    var pN = Params(p0: UInt32(H), p1: 0, f0: 1e-6)
    var pQ = Params(p0: UInt32(H), p1: UInt32(H), p2: 0, p3: UInt32(batch))
    var pKV = Params(p0: UInt32(2 * KV), p1: UInt32(H), p2: 0, p3: UInt32(batch))
    var pR = Params(p0: UInt32(H), p1: UInt32(KV), p2: UInt32(DIM), p3: UInt32(basePos), p4: UInt32(LIMIT))
    var pA = Params(p0: UInt32(H), p1: UInt32(KV), p2: UInt32(DIM), p3: UInt32(basePos), f0: 1.0 / sqrt(Float(DIM)), p4: UInt32(LIMIT))
    var pO = Params(p0: UInt32(H), p1: UInt32(H), p2: 1, p3: UInt32(batch))
    var pGU = Params(p0: UInt32(M), p1: UInt32(H), p2: 0, p3: UInt32(batch))
    var pS = Params(p0: UInt32(batch * M))
    var pD = Params(p0: UInt32(H), p1: UInt32(M), p2: 1, p3: UInt32(batch))

    for lay in layers {
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(lay.inNorm, offset: 0, index: 0); enc.setBuffer(xBuf, offset: 0, index: 1); enc.setBuffer(yBuf, offset: 0, index: 2)
        enc.setBytes(&pN, length: MemoryLayout<Params>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: batch, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(lay.qIsQ6 ? pQ6 : pQ4)
        enc.setBuffer(lay.q, offset: 0, index: 0); enc.setBuffer(yBuf, offset: 0, index: 1); enc.setBuffer(qBuf, offset: 0, index: 2)
        enc.setBytes(&pQ, length: MemoryLayout<Params>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: gx(H), height: gy, depth: 1), threadsPerThreadgroup: tg128)

        enc.setComputePipelineState(pQ6)
        enc.setBuffer(lay.kv, offset: 0, index: 0); enc.setBuffer(yBuf, offset: 0, index: 1); enc.setBuffer(kvBuf, offset: 0, index: 2)
        enc.setBytes(&pKV, length: MemoryLayout<Params>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: gx(2 * KV), height: gy, depth: 1), threadsPerThreadgroup: tg128)

        enc.setComputePipelineState(pRope)
        enc.setBuffer(freqs, offset: 0, index: 0); enc.setBuffer(kvBuf, offset: 0, index: 1); enc.setBuffer(qBuf, offset: 0, index: 2); enc.setBuffer(lay.kvCache, offset: 0, index: 3)
        enc.setBytes(&pR, length: MemoryLayout<Params>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: HEADS + KV_HEADS, height: batch, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        enc.setComputePipelineState(pAttn)
        enc.setBuffer(lay.kvCache, offset: 0, index: 0); enc.setBuffer(qBuf, offset: 0, index: 1); enc.setBuffer(attnBuf, offset: 0, index: 2)
        enc.setBytes(&pA, length: MemoryLayout<Params>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: HEADS, height: batch, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(lay.oIsQ6 ? pQ6 : pQ4)
        enc.setBuffer(lay.o, offset: 0, index: 0); enc.setBuffer(attnBuf, offset: 0, index: 1); enc.setBuffer(xBuf, offset: 0, index: 2)
        enc.setBytes(&pO, length: MemoryLayout<Params>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: gx(H), height: gy, depth: 1), threadsPerThreadgroup: tg128)

        enc.setComputePipelineState(pNorm)
        enc.setBuffer(lay.postNorm, offset: 0, index: 0); enc.setBuffer(xBuf, offset: 0, index: 1); enc.setBuffer(yBuf, offset: 0, index: 2)
        enc.setBytes(&pN, length: MemoryLayout<Params>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: batch, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        if isDec {
            // Fused Gate + Up + SiLU in 1 dispatch!
            enc.setComputePipelineState(pSwiglu)
            enc.setBuffer(lay.gate, offset: 0, index: 0); enc.setBuffer(lay.up, offset: 0, index: 1)
            enc.setBuffer(yBuf, offset: 0, index: 2); enc.setBuffer(gateBuf, offset: 0, index: 3)
            enc.setBytes(&pGU, length: MemoryLayout<Params>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: gx(M), height: 1, depth: 1), threadsPerThreadgroup: tg128)
        } else {
            enc.setComputePipelineState(pGemmQ4)
            enc.setBuffer(lay.gate, offset: 0, index: 0); enc.setBuffer(yBuf, offset: 0, index: 1); enc.setBuffer(gateBuf, offset: 0, index: 2)
            enc.setBytes(&pGU, length: MemoryLayout<Params>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: gx(M), height: gy, depth: 1), threadsPerThreadgroup: tg128)

            enc.setBuffer(lay.up, offset: 0, index: 0); enc.setBuffer(yBuf, offset: 0, index: 1); enc.setBuffer(upBuf, offset: 0, index: 2)
            enc.setBytes(&pGU, length: MemoryLayout<Params>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: gx(M), height: gy, depth: 1), threadsPerThreadgroup: tg128)

            enc.setComputePipelineState(pSilu)
            enc.setBuffer(gateBuf, offset: 0, index: 0); enc.setBuffer(upBuf, offset: 0, index: 1)
            enc.setBytes(&pS, length: MemoryLayout<Params>.size, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: (batch * M + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        enc.setComputePipelineState(lay.downIsQ6 ? pQ6 : pQ4)
        enc.setBuffer(lay.down, offset: 0, index: 0); enc.setBuffer(gateBuf, offset: 0, index: 1); enc.setBuffer(xBuf, offset: 0, index: 2)
        enc.setBytes(&pD, length: MemoryLayout<Params>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: gx(H), height: gy, depth: 1), threadsPerThreadgroup: tg128)
    }

    if headCount > 0 {
        let tokOff = batch - headCount
        var pFN = Params(p0: UInt32(H), p1: UInt32(tokOff), f0: 1e-6)
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(finalNorm, offset: 0, index: 0); enc.setBuffer(xBuf, offset: 0, index: 1); enc.setBuffer(yBuf, offset: 0, index: 2)
        enc.setBytes(&pFN, length: MemoryLayout<Params>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: headCount, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var pH = Params(p0: UInt32(V), p1: UInt32(H), p2: 0, p3: UInt32(headCount))
        if headCount == 1 {
            enc.setComputePipelineState(pGemvQ6)
            enc.setBuffer(lmHead, offset: 0, index: 0); enc.setBuffer(yBuf, offset: 0, index: 1); enc.setBuffer(logitsBuf, offset: 0, index: 2)
            enc.setBytes(&pH, length: MemoryLayout<Params>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (V + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: tg128)
        } else {
            enc.setComputePipelineState(pGemmQ6)
            enc.setBuffer(lmHead, offset: 0, index: 0); enc.setBuffer(yBuf, offset: 0, index: 1); enc.setBuffer(logitsBuf, offset: 0, index: 2)
            enc.setBytes(&pH, length: MemoryLayout<Params>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (V + 31) / 32, height: (headCount + 15) / 16, depth: 1), threadsPerThreadgroup: tg128)
        }
    }
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    if let err = cmd.error { fatalError("Metal command failed: \(err)") }
}

// Warmup
runChunk(batch: 1, basePos: 0, headCount: 1)
runChunk(batch: 16, basePos: 0, headCount: 16)

for prefix in [32, 128, 512] {
    let t0 = CFAbsoluteTimeGetCurrent()
    var pos = 0
    while pos < prefix {
        let ch = min(MAX_CHUNK, prefix - pos)
        runChunk(batch: ch, basePos: pos, headCount: pos + ch == prefix ? 1 : 0)
        pos += ch
    }
    let tReady = CFAbsoluteTimeGetCurrent()
    let decSteps = 64
    for i in 0..<decSteps {
        runChunk(batch: 1, basePos: prefix + i, headCount: 1)
    }
    let tEnd = CFAbsoluteTimeGetCurrent()
    let pfMs = (tReady - t0) * 1000.0
    let pfTps = Double(prefix) / (tReady - t0)
    let decTps = Double(decSteps) / (tEnd - tReady)
    let lp = logitsBuf.contents().bindMemory(to: Float.self, capacity: V)
    let finite = lp[0].isFinite && lp[V - 1].isFinite
    precondition(finite, "Non-finite logits detected")
    print(String(format: "BENCH prefix=%d prefill_ms=%.1f prefill_tps=%.1f decode_tps=%.2f phys_mib=%.1f finite=%d",
                 prefix, pfMs, pfTps, decTps, physFootprintMiB(), finite ? 1 : 0))
}

// Measure full 42-layer + full-vocab lm_head Speculative Verification Latency (K=4, 8, 16 tokens in 1 pass!)
for k in [4, 8, 16] {
    let reps = 16
    let t0 = CFAbsoluteTimeGetCurrent()
    for _ in 0..<reps {
        runChunk(batch: k, basePos: 128, headCount: k)
    }
    let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(reps)
    let maxTps = Double(k) * 1000.0 / ms
    let eff50 = Double(k) * 0.5 * 1000.0 / ms
    let eff75 = Double(k) * 0.75 * 1000.0 / ms
    print(String(format: "SPEC_VERIFY K=%d step_ms=%.2f eff_50pct_tps=%.1f eff_75pct_tps=%.1f ceiling_100pct_tps=%.1f",
                 k, ms, eff50, eff75, maxTps))
}
