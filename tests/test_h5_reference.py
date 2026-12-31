import unittest
from prawn.h5_reference import bf16_bytes, visible, slot, reusable_prefix


class H5Tests(unittest.TestCase):
    def test_windows(self):
        for layer in range(30):
            start = 0 if (layer+1) % 6 == 0 else 4097
            positions = visible(layer, 8193)
            self.assertEqual(positions.start, start)
            self.assertEqual(len({slot(layer, p) for p in positions}), len(positions))

    def test_capacity(self):
        self.assertEqual(bf16_bytes(4096), 188743680)
        self.assertEqual(bf16_bytes(131072), 1163919360)
        self.assertEqual(bf16_bytes(131073)-bf16_bytes(131072), 5*1536)

    def test_prefix(self):
        self.assertEqual(reusable_prefix([1,2,3], [1,2,4]), 2)
        self.assertEqual(reusable_prefix(range(5000), range(6000)), 5000)
        self.assertEqual(reusable_prefix(range(5000), range(4500)), 0)
