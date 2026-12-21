import unittest
from native_worker import Worker
from rattlecv import Frame, run_batch


class NativeTest(unittest.TestCase):
    def test_stream(self):
        frames = [Frame([]),Frame([(0,0,2,2,i,100) for i in range(1200)]),
                  Frame([(0,0,5,5,1,50)]*3),Frame([],1,1,1)]
        with Worker() as worker:
            self.assertEqual([worker.detect(f) for f in frames],run_batch(frames))
            with self.assertRaises(ValueError):
                worker.detect(Frame([],0,1,0))
            self.assertEqual(worker.detect(frames[2]),[0])
        with self.assertRaises(RuntimeError):
            worker.detect(frames[0])


if __name__=="__main__":
    unittest.main()
