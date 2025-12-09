def normalize(text):
    return " ".join(text.split()).strip()

def log(msg):
    print(f"[LOG]: {msg}")
