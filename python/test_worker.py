import unittest
import rattlecv as rcv


class NativeTest(unittest.TestCase):
    def test_stream(self):
        frames = [rcv.Frame([]),rcv.Frame([(0,0,2,2,i,100) for i in range(1200)]),
                  rcv.Frame([(0,0,5,5,1,50)]*3),rcv.Frame([],1,1,1)]
        with rcv.Worker() as worker:
            self.assertEqual([worker.detect(f) for f in frames],rcv.run_batch(frames))
            with self.assertRaises(ValueError):
                worker.detect(rcv.Frame([],0,1,0))
            self.assertEqual(worker.detect(frames[2]),[0])
        with self.assertRaises(RuntimeError):
            worker.detect(frames[0])


if __name__=="__main__":
    unittest.main()
