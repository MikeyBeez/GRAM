import os, yaml, torch
os.environ.setdefault("WANDB_MODE","disabled")
import pretrain
from pretrain import PretrainConfig, create_dataloader
from utils.functions import load_model_class
BASE="checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_sudoku_baseline"
CKPT=BASE+"/step_390620"
cfgd=yaml.safe_load(open(BASE+"/all_config.yaml"))
try:
    cfg=PretrainConfig(**cfgd)
except Exception as e:
    print("cfg err, retrying minimal:", e)
    raise
loader,meta=create_dataloader(cfg,"test",test_set_mode=True,epochs_per_iter=1,global_batch_size=cfg.global_batch_size,rank=0,world_size=1)
arch=cfgd["arch"]
mcfg=dict({k:v for k,v in arch.items() if k not in ("name","loss")}, batch_size=cfg.global_batch_size, vocab_size=meta.vocab_size, seq_len=meta.seq_len, num_puzzle_identifiers=meta.num_puzzle_identifiers, causal=False)
with torch.device("cuda"):
    model=load_model_class(arch["name"])(mcfg)
    model=load_model_class(arch["loss"]["name"])(model, loss_type=arch["loss"]["loss_type"])
sd=torch.load(CKPT,map_location="cuda")
sd={(k[10:] if k.startswith("_orig_mod.") else k):v for k,v in sd.items()}
model.load_state_dict(sd, assign=True); model.eval()
NCAP=40; ex=cnt=ac=0.0; nb=0
with torch.inference_mode():
    for sname,batch,gbs in loader:
        batch={k:v.cuda() for k,v in batch.items()}
        with torch.device("cuda"):
            carry=model.initial_carry(batch)
        while True:
            carry,loss,metrics,preds,fin=model(carry=carry,batch=batch,return_keys=set())
            if fin: break
        ex+=float(metrics["exact_accuracy"]); cnt+=float(metrics["count"]); ac+=float(metrics["accuracy"]); nb+=1
        print("batch", nb, "test_exact=", round(ex/max(cnt,1),4), "cum_count=", int(cnt), flush=True)
        if nb>=NCAP: break
print("=== TEST exact_accuracy=", round(ex/max(cnt,1),4), "per_cell=", round(ac/max(cnt,1),4), "over", int(cnt), "puzzles ===", flush=True)
