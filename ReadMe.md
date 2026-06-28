# Graph Anti-Reflection Coating for Heterophilic Message Passing

<img width="1826" height="649" alt="Image" src="https://github.com/user-attachments/assets/2626ccf3-5733-4ebf-803e-10c3b1cceecd" />

## Overview

We propose **Graph Anti-Reflection Coating (GARC)**, a lightweight edge-interface layer that separates edge participation, source transfer, and endpoint contrast via learned impedances and a geometric-mean virtual coating, enabling useful heterophilic messages to pass without erasing mismatch. 


## Execution

To train GARC on benchmark datasets (e.g., Cora, Citeseer, Pubmed, Chameleon, Squirrel, Actor, Cornell, Texas, Wisconsin) from 0 to 8:
- python garc.py 0   # Cora
- python garc.py 1   # Citeseer
- python garc.py 2   # Pubmed
- ...
- python garc.py 8   # Wisconsin

