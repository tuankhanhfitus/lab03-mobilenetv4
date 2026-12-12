"""Unit tests with tiny synthetic tensors; no data download/checkpoint needed."""
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from PIL import Image

spec = importlib.util.spec_from_file_location('resolution', Path(__file__).resolve().parents[1]/'scripts'/'eval_resolution.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class Tests(unittest.TestCase):
    def test_metrics(self):
        c = torch.zeros(37,37,dtype=torch.long)
        c[0,0]=8; c[0,1]=1; c[1,0]=2; c[1,1]=9
        m=r.metrics(c)
        self.assertEqual(m['correct'],17)
        self.assertAlmostEqual(m['accuracy_pct'],85)
        self.assertAlmostEqual(m['macro_f1_pct'],100*(16/19+18/21)/37)

    def test_conv_linear_macs(self):
        model=nn.Sequential(nn.Conv2d(3,6,3,padding=1,groups=3,bias=False),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(6,37))
        for size in (16,8):
            x=torch.zeros(1,3,size,size)
            c=r.complexity(model,x)
            self.assertEqual(c['conv_linear_macs'],6*size*size*9+6*37)
            self.assertEqual(c['parameters'],54+222+37)
        self.assertFalse(model[0]._forward_hooks)

    def test_selection(self):
        rows=[{'size':224,'accuracy_pct':80,'latency_ms':20}, {'size':192,'accuracy_pct':79,'latency_ms':15}, {'size':160,'accuracy_pct':77,'latency_ms':10}, {'size':128,'accuracy_pct':72,'latency_ms':7}]
        self.assertEqual(r.select(rows,2,20),192)
        self.assertEqual(r.select(rows,.5,20),224)
        self.assertEqual(r.select(rows,2,30),224)

    def test_timing(self):
        m=r.timing([10,20,30,40])
        self.assertEqual(m['latency_ms'],25)
        self.assertEqual(m['p95_ms'],40)
        self.assertEqual(m['throughput_img_s'],40)

    def test_split_and_image_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); f=root/'split.csv'
            f.write_text('split,image,label\ntrain,a.jpg,0\nvalidation,b.jpg,1\ntest,c.jpg,2\n')
            g=r.read_split(f); self.assertEqual(g['val'],[('b.jpg',1)])
            Image.new('RGB',(300,200),(100,120,130)).save(root/'b.jpg')
            model=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(3,37)).eval()
            for size in r.SIZES:
                view=r.PetView(root,g['val'],size)
                x,y,name=view[0]; self.assertEqual(tuple(x.shape),(3,size,size)); self.assertEqual(y,1)
                with (root/'out.csv').open('w',newline='') as output:
                    m=r.evaluate(model,view,1,size,'val',csv.writer(output))
                self.assertEqual(m['images'],1)
            f.write_text('split,image,label\ntrain,a.jpg,0\ntest,a.jpg,0\n')
            with self.assertRaises(ValueError): r.read_split(f)

if __name__=='__main__': unittest.main()
