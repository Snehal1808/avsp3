"""
Experimental LSTM autoencoder for unsupervised telemetry anomaly detection.
This is a research experiment; it is NOT loaded by the production dashboard.
Requires torch. Train only after preparing a cycle-ordered telemetry CSV with
engine_id, cycle and sensor_1..sensor_21 columns.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SENSORS = [f"sensor_{i}" for i in range(1,22)]

class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features=21, hidden=64, latent=16):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.output = nn.Linear(hidden, n_features)
    def forward(self, x):
        _, (h, _) = self.encoder(x)
        z = self.to_latent(h[-1])
        repeated = self.from_latent(z).unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder(repeated)
        return self.output(decoded)

def windows(frame, length):
    values = frame[SENSORS].astype("float32").to_numpy()
    if len(values) < length:
        return np.empty((0,length,len(SENSORS)),dtype="float32")
    return np.stack([values[i:i+length] for i in range(len(values)-length+1)])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--csv",required=True)
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--window",type=int,default=30)
    parser.add_argument("--output",default="models/lstm_autoencoder.pt")
    args=parser.parse_args()
    df=pd.read_csv(args.csv).sort_values(["engine_id","cycle"])
    missing=[c for c in SENSORS if c not in df]
    if missing: raise ValueError(f"Missing sensor columns: {missing}")
    chunks=[windows(g,args.window) for _,g in df.groupby("engine_id")]
    X=np.concatenate([c for c in chunks if len(c)],axis=0)
    if len(X)<10: raise ValueError("Not enough windows to train.")
    mean=X.mean(axis=(0,1),keepdims=True); std=X.std(axis=(0,1),keepdims=True)+1e-6
    X=(X-mean)/std
    device="cuda" if torch.cuda.is_available() else "cpu"
    loader=DataLoader(TensorDataset(torch.tensor(X)),batch_size=64,shuffle=True)
    model=LSTMAutoencoder().to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    loss_fn=nn.MSELoss()
    for epoch in range(args.epochs):
        model.train(); total=0
        for (batch,) in loader:
            batch=batch.to(device); opt.zero_grad()
            loss=loss_fn(model(batch),batch); loss.backward(); opt.step()
            total+=loss.item()*len(batch)
        print(f"Epoch {epoch+1}/{args.epochs} - reconstruction_loss={total/len(X):.6f}")
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":model.cpu().state_dict(),"mean":mean,"std":std,
                "window":args.window,"sensor_columns":SENSORS},out)
    print(f"Saved experimental checkpoint: {out}")

if __name__=="__main__": main()
