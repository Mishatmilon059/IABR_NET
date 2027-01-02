# Full run: অন্য PC-তে চালানোর নিয়ম

এই folder-টা একাই যথেষ্ট, বাইরের কোনো file লাগে না। কী বদলেছে আর pass-এর শর্ত কী, তা `PLAN.md`-তে।

**লাগবে:** NVIDIA GPU (৮ GB বা বেশি memory), Python 3.10 বা নতুন, বেশি CPU core হলে ভালো (classical অংশ CPU-তে চলে), ৫ GB খালি জায়গা।

## ধাপ
Folder-টা copy করে তার ভেতরে terminal খুলুন।

1. **PyTorch বসান (CUDA version)।** https://pytorch.org/get-started/locally/ থেকে ওই PC-র command নিন। তারপর:
```
pip install -r requirements.txt
```
2. **ছোট পরীক্ষা (কয়েক মিনিট)।** শেষে `ALL DONE` দেখালে সব ঠিক আছে। এর সংখ্যাগুলো অর্থহীন।
```
python run_all.py smoke
```
3. **কত ঘণ্টা লাগবে দেখুন।** শুধু training-এর হিসাব দেখায়, test আর classical আলাদা।
```
python run_all.py bench
```
4. **আসল run।**
```
python run_all.py all
```

- একাধিক GPU থাকলে নিজে থেকেই সব ব্যবহার করে। নির্দিষ্ট GPU: `--gpus 0,1`। ২৪ GB বা বেশি memory হলে `--per-gpu 2` দিয়ে একসাথে দুটো training চালানো যায়।
- সময় বেশি লাগলে **শুরু করার আগে** `--scale 0.5` দিন (training অর্ধেক)। মাঝপথে বদলানো যাবে না।
- PC-র sleep বন্ধ রাখুন।

## বন্ধ হয়ে গেলে
একই command আবার দিন। শেষ হওয়া অংশ বাদ যাবে, training শেষ save থেকে চলবে (প্রতি ৫০০ step-এ save হয়)। কী কী শেষ:
```
python run_all.py status
```

## সব ফল কোথায় থাকে (`results/`)
| File | কী |
|---|---|
| `RESULTS_TABLE.md`, `scored.json` | চূড়ান্ত table আর pass/fail |
| `model_*.pt` | trained network |
| `state_*.pt` | চলমান training-এর save, শেষ হলে মুছে যায় |
| `train_*.csv` | training-এর loss |
| `net_*.npz`, `classical_*.npz` | প্রতিটা scene-এ বের করা কোণ |
| `schedule_*.json`, `classical_*_val_*.json` | validation-এ কোনটা বাছা হয়েছে |
| `logs/` | প্রতিটা অংশের log |
| `settings.json` | GPU, version, শুরুর সময় |

শেষ হলে `results_to_send.zip` তৈরি হয়। **এই একটা file এনে দিলেই হবে।**
মাঝপথে table দেখতে: `python score.py results`

## GPU পরীক্ষার ফল (2 Jan 2027, Kaggle Tesla T4)

- `check_resume.py`, `run_all.py smoke`, `run_all.py bench` তিনটাই পাশ করেছে। মাঝপথে থামিয়ে আবার চালালে weight-এর সর্বোচ্চ পার্থক্য 3.3e-07।
- T4-এ training-এর গতি মিনিটে 57-58 ধাপ। একটা seed প্রায় 20.4 ঘণ্টা, তিনটা seed আর fixed-beam control মিলিয়ে একটা T4-এ প্রায় 67 ঘণ্টা (শুধু training, পরীক্ষা আর classical অংশ বাদে)।
- একটা training-এ সর্বোচ্চ GPU memory 3.7 GB।
- অন্য GPU-তে সময় জানতে `python run_all.py bench` চালান।
