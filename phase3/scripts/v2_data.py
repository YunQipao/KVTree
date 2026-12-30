"""The 20M study has its own endpoint list, training stream and LR horizon."""
from scripts.study import *
from scripts import study
from src.models.native_tree import TorchOps,ops
ROOT=Path('work')
TOTAL=20000000
STEPS=4883

def train_data():
    x=tokens('train',TOTAL+1)
    arr=torch.as_tensor(x.astype(np.int64),device='cuda')
    xs=F.pad(arr[:-1],(0,STEPS*SIZE-TOTAL),value=50256).view(STEPS,B,T)
    ys=F.pad(arr[1:],(0,STEPS*SIZE-TOTAL),value=-100).view(STEPS,B,T)
    assert int(ys.ne(-100).sum())==TOTAL and int(ys[-1].ne(-100).sum())==3328
    return xs,ys,hashlib.sha256(x.tobytes()).hexdigest()

def lr(i):
    if i<=100:return .001*i/100
    return .0001+.00045*(1+math.cos(math.pi*(i-100)/(STEPS-100)))

def enable_eval(folder,arms):
    study.CK,study.TAGS=folder,arms
