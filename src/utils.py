import matplotlib.pyplot as plt
import numpy as np
import os

def parse_card_name(card_name):
    """
    Convert card label like '10♥' into suit and value.
    """
    value_map = {'A':1, 'J':11, 'Q':12, 'K':13}
    suit_map = {
        "h": "Hearts",
        "s": "Spades",
        "c": "Clubs",
        "d": "Diamonds"
    }
    
    value = card_name[:-1]
    suit_symbol = card_name[-1]
    
    if value in value_map:
        value = value_map[value]
    else:
        value = int(value)
    
    suit = suit_map[suit_symbol]
    return suit, value
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

