#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

from perturb_base_bi_v5 import main

if __name__ == "__main__":
    main(metric="ratio")