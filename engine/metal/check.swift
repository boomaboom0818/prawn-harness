import Foundation
import Metal

// Run from engine/ on Apple Silicon with swift metal/check.swift.
guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue()
else { fatalError("Metal unavailable") }
let source = try String(contentsOfFile: "metal/projection.metal", encoding: .utf8)
let library = try device.makeLibrary(source: source, options: nil)
print(device.name)

func check(_ name: String, _ tokens: Int, _ cols: Int, _ rows: Int) throws {
    let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
    let width = pipeline.threadExecutionWidth
    let weights = device.makeBuffer(length: rows * cols * 2, options: .storageModeShared)!
    let inputs = device.makeBuffer(length: tokens * cols * 4, options: .storageModeShared)!
    let outputs = device.makeBuffer(length: tokens * rows * 4, options: .storageModeShared)!
    let w = weights.contents().bindMemory(to: UInt16.self, capacity: rows * cols)
    let x = inputs.contents().bindMemory(to: Float.self, capacity: tokens * cols)
    let y = outputs.contents().bindMemory(to: Float.self, capacity: tokens * rows)
    var seed: UInt32 = 42
    func sample() -> Float {
        seed = 1664525 &* seed &+ 1013904223
        return Float(Int(seed >> 16) - 32768) / 262144
    }
    for i in 0..<(rows * cols) { w[i] = UInt16(sample().bitPattern >> 16) }
    for i in 0..<(tokens * cols) { x[i] = sample() }
    for i in 0..<(tokens * rows) { y[i] = .nan }
    var shape = SIMD2<UInt32>(UInt32(cols), UInt32(rows))
    let command = queue.makeCommandBuffer()!
    let encoder = command.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(weights, offset: 0, index: 0)
    encoder.setBuffer(inputs, offset: 0, index: 1)
    encoder.setBuffer(outputs, offset: 0, index: 2)
    encoder.setBytes(&shape, length: MemoryLayout.size(ofValue: shape), index: 3)
    encoder.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    if let error = command.error { throw error }
    var worst = 0.0
    for t in 0..<tokens {
        for r in 0..<rows {
            var expected = 0.0
            for c in 0..<cols {
                let weight = Float(bitPattern: UInt32(w[r * cols + c]) << 16)
                expected += Double(weight) * Double(x[t * cols + c])
            }
            let error = abs(expected - Double(y[t * rows + r]))
            precondition(error < 0.00002, "projection mismatch at token \(t), row \(r)")
            worst = max(worst, error)
        }
    }
    print(name, cols, rows, "max error", worst)
}

for (cols, rows) in [(37, 9), (2048, 256), (2048, 2048), (6144, 2048)] {
    try check("decode_one", 1, cols, rows)
    try check("prefill_four", 4, cols, rows)
}
