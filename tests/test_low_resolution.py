import sys
import unittest
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_low_resolution import train_epoch, subset, select, TrainView
from PIL import Image
import tempfile

class Tests(unittest.TestCase):
    def test_train_updates(self):
        m=nn.Sequential(nn.Flatten(),nn.Linear(4,37)); before=m[1].weight.detach().clone()
        data=TensorDataset(torch.ones(4,1,2,2),torch.tensor([0,1,2,3]),torch.arange(4))
        result=train_epoch(m,DataLoader(data,batch_size=2),torch.optim.AdamW(m.parameters(),lr=.01))
        self.assertGreater(result['loss'],0); self.assertFalse(torch.equal(before,m[1].weight))
    def test_subset(self):
        self.assertEqual(len(subset([(str(i),i%37) for i in range(111)])),74)
    def test_select(self):
        self.assertEqual(select([dict(size=224,accuracy_pct=85,latency_ms=10),dict(size=160,accuracy_pct=84,latency_ms=7)],2,20),160)
        self.assertEqual(select([dict(size=224,accuracy_pct=85,latency_ms=10),dict(size=160,accuracy_pct=80,latency_ms=7)],2,20),224)
    def test_image_shape(self):
        with tempfile.TemporaryDirectory() as d:
            Image.new('RGB',(200,250)).save(Path(d)/'a.jpg')
            for s in (224,192,160):
                x,y,_=TrainView(Path(d),[('a.jpg',0)],s)[0]; self.assertEqual(tuple(x.shape),(3,s,s)); self.assertEqual(y,0)
if __name__=='__main__': unittest.main()
