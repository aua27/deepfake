import torch, numpy as np
model = torch.jit.load("outputs/clf_ep6_torchscript.pt")
model.eval()

emb = np.load("data/embeddings/LJ015_0213_gen_wav.npz")["emb"]
with torch.no_grad():
    score = torch.softmax(model(torch.tensor(emb).unsqueeze(0)), dim=1)[0,1].item()
print("Fake-probability:", score)