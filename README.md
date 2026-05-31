# CMP vs DMP Kaggle-style Simulation

Project nay tao dataset mo phong kieu Kaggle va notebook Jupyter de so sanh hieu qua giua hai nhom `CMP` va `DMP`.

Gia dinh trong notebook:

- `CMP` = Campaign Management Platform
- `DMP` = Data Management Platform

Neu ban muon `CMP` la Consent Management Platform, co the doi ten/ngu canh trong markdown, con pipeline phan tich van dung vi dataset da co cot `platform`.

## Cau truc

- `data/synthetic_cmp_dmp_events.csv`: dataset mo phong
- `src/generate_synthetic_data.py`: script tao lai dataset
- `notebooks/cmp_vs_dmp_analysis.ipynb`: notebook phan tich CMP vs DMP
- `requirements.txt`: thu vien can cai

## Chay notebook

```powershell
cd C:\Users\ADMIN\Desktop\cmp_vs_dmp_kaggle_sim
python -m pip install -r requirements.txt
python -m jupyter notebook
```

Sau do mo file:

```text
notebooks/cmp_vs_dmp_analysis.ipynb
```

## Tao lai data

```powershell
python src/generate_synthetic_data.py
```
