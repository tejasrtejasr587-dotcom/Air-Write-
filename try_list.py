import os
for p in os.listdir():
    if not p.startswith('.'):
        print(p)