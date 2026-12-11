"""Smoke test: runs a tiny GPU matmul + a few training steps on Kaggle.

    conda run -n ML python example.py
"""
import kmodal

app = kmodal.App("kmodal-demo")


@app.function(gpu="T4")
def gpu_info(n: int = 4096):
    import time, torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(n, n, device=dev)
    t = time.time()
    for _ in range(10):
        y = x @ x
    if dev == "cuda":
        torch.cuda.synchronize()
    return {
        "device": dev,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "torch": torch.__version__,
        "matmul_10x_sec": round(time.time() - t, 3),
        "checksum": float(y[0, 0]),
    }


@app.function(gpu="T4")
def train(lr: float, steps: int = 200):
    import torch, torch.nn as nn

    torch.manual_seed(0)
    dev = "cuda"
    X = torch.randn(4096, 32, device=dev)
    w_true = torch.randn(32, 1, device=dev)
    y = X @ w_true + 0.1 * torch.randn(4096, 1, device=dev)
    model = nn.Linear(32, 1).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for step in range(steps):
        loss = ((model(X) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f}", flush=True)
    torch.save(model.state_dict(), "model.pt")  # lands in kmodal_outputs/<slug>/
    return {"lr": lr, "final_loss": loss.item()}


if __name__ == "__main__":
    print(gpu_info.remote())
    print(train.remote(lr=0.05))
    # Hyperparameter sweep, one Kaggle job per value (2 at a time):
    # print(train.map([0.01, 0.05, 0.1]))
