# scripts/flag_files.py
import csv, os
THRESH = 0.5
outf = "flagged_files.txt"
with open("scores.csv","r",encoding="utf-8") as f, open(outf,"w",encoding="utf-8") as o:
    for line in f:
        path, score, label = line.strip().split(",")
        if float(score) >= THRESH:
            o.write(f"{path},{score},{label}\n")
print("Wrote flagged files to", outf)
