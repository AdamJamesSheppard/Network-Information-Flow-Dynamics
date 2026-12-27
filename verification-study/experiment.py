import numpy as np
W0=np.array([[.65,.25,.10],[.35,.55,.10],[.45,.10,.45]])
W1=np.array([[.35,.50,.15],[.20,.55,.25],[.10,.60,.30]])
P0=np.array([.64,.23,.09,.04])
M,K=3,4
def W(n): return W0 if n%2==0 else W1
