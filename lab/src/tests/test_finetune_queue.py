"""Unit test for InfoNCE loss and FIFO memory queue."""

import unittest
import numpy as np


class TestInfoNCELogic(unittest.TestCase):
    def test_queue_pointer_and_wrap(self):
        # Implement queue update in pure numpy to verify circular buffer logic
        queue_size = 10
        dim = 4
        queue = np.zeros((queue_size, dim), dtype=np.float32)
        queue_ptr = 0

        def dequeue_and_enqueue(q, ptr, keys):
            b = keys.shape[0]
            if ptr + b <= queue_size:
                q[ptr : ptr + b] = keys
                ptr = (ptr + b) % queue_size
            else:
                rem = queue_size - ptr
                q[ptr:] = keys[:rem]
                q[: b - rem] = keys[rem:]
                ptr = b - rem
            return ptr

        # Enqueue 4
        k1 = np.ones((4, dim), dtype=np.float32) * 1.0
        queue_ptr = dequeue_and_enqueue(queue, queue_ptr, k1)
        self.assertEqual(queue_ptr, 4)
        np.testing.assert_array_equal(queue[0:4], k1)

        # Enqueue 4
        k2 = np.ones((4, dim), dtype=np.float32) * 2.0
        queue_ptr = dequeue_and_enqueue(queue, queue_ptr, k2)
        self.assertEqual(queue_ptr, 8)
        np.testing.assert_array_equal(queue[4:8], k2)

        # Enqueue 4 (wraps around 10: 2 at end, 2 at start)
        k3 = np.ones((4, dim), dtype=np.float32) * 3.0
        queue_ptr = dequeue_and_enqueue(queue, queue_ptr, k3)
        self.assertEqual(queue_ptr, 2)
        np.testing.assert_array_equal(queue[8:10], k3[:2])
        np.testing.assert_array_equal(queue[0:2], k3[2:])
        np.testing.assert_array_equal(queue[2:4], k1[2:])

    def test_infonce_loss_math(self):
        # Simple 2-pair batch
        # q1, q2 and d1, d2
        # sim(q1, d1) = 1.0, sim(q1, d2) = 0.0
        tau = 0.1
        sim = np.array([[1.0, 0.0], [0.0, 1.0]]) / tau
        # Softmax cross entropy with target 0 for row 0, 1 for row 1
        exp_sim = np.exp(sim)
        probs = exp_sim / np.sum(exp_sim, axis=1, keepdims=True)
        loss = -0.5 * (np.log(probs[0, 0]) + np.log(probs[1, 1]))
        expected = -np.log(np.exp(10.0) / (np.exp(10.0) + 1.0))
        self.assertAlmostEqual(loss, expected, places=4)


if __name__ == "__main__":
    unittest.main()

