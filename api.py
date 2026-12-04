import os
import subprocess
import tempfile
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BASE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(BASE, "solver.exe" if os.name == "nt" else "solver")
if not os.path.exists(EXE):
    subprocess.run(["gcc", os.path.join(BASE, "solver.c"), "-O2", "-o", EXE, "-lm"], check=True)

class Params(BaseModel):
    spot: float = 8400
    strike: float = 8600
    days: float = 30
    vol: float = 18
    rate: float = 7

@app.get("/")
def health():
    return {"status": "Black-Scholes C99 API is live"}

@app.post("/solve")
def solve(p: Params):
    stdin = f"{p.spot}\n{p.strike}\n{p.days}\n{p.vol}\n{p.rate}\n"
    with tempfile.TemporaryDirectory() as td:
        subprocess.run([EXE], input=stdin, text=True, check=True, cwd=td)
        summary = pd.read_csv(os.path.join(td, "summary.csv")).iloc[0].to_dict()
        grid = pd.read_csv(os.path.join(td, "results.csv")).to_dict(orient="records")
        evo = pd.read_csv(os.path.join(td, "evolution.csv")).to_dict(orient="records")
    return {"summary": summary, "grid": grid, "evolution": evo}
