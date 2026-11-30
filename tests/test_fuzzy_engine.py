import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fuzzy_engine import evaluate,fuzzify
def test_membership_at_60(): assert fuzzify(60)['Tinggi']==0.5
def test_score_range():
 for p,d in [(0,0),(100,100),(50,50),(60,75)]: assert 0<=evaluate(p,d)['score']<=100
def test_bad_input():
 try: evaluate(101,40)
 except ValueError: return
 assert False
