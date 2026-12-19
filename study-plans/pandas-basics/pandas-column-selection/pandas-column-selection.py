import pandas as pd

def select_column(data: dict, column: str) -> dict:
    """
    Returns a dictionary with values as a list and length as an integer.
    """
    d = pd.DataFrame(data)
    s = d[column]
    return {"values": s.to_list(), "length": s.shape[0]} 
    # pass
