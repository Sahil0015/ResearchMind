"""Temporary script to fix mojibake encoding in main.py. Delete after use."""
import pathlib

p = pathlib.Path("main.py")
raw = p.read_bytes()

# The file was UTF-8 but got re-encoded through cp1252/latin-1 by PowerShell Set-Content.
# Try to recover: decode as UTF-8, then re-encode each mojibake char cluster
text = raw.decode("utf-8")

# Print hex of first mojibake occurrence to identify the exact pattern
idx = text.find("\u00e2")
if idx >= 0:
    chars = text[idx:idx+3]
    print(f"Found mojibake at pos {idx}: {[hex(ord(c)) for c in chars]}")
    # Try interpreting as latin-1 -> re-decode as UTF-8
    try:
        fixed = chars.encode("latin-1").decode("utf-8")
        print(f"  Decoded to: {repr(fixed)}")
    except Exception as e:
        print(f"  latin-1 decode failed: {e}")
    # Try cp1252
    try:
        fixed = chars.encode("cp1252").decode("utf-8")
        print(f"  cp1252 decoded to: {repr(fixed)}")
    except Exception as e:
        print(f"  cp1252 decode failed: {e}")

# Check the actual byte patterns for the box-drawing chars
idx2 = text.find("\u00e2\u0080")
if idx2 < 0:
    idx2 = text.find("\u00c3\u00a2")
if idx2 < 0:
    # Look for the actual raw chars
    for i, c in enumerate(text):
        if ord(c) == 0xe2:
            print(f"Raw 0xe2 at pos {i}: next chars = {[hex(ord(x)) for x in text[i:i+5]]}")
            break

# Let's check what code point range the mojibake chars are in
print("\nAll unique chars with ord > 127 in the file:")
high_chars = sorted(set(c for c in text if ord(c) > 127))
for c in high_chars:
    print(f"  U+{ord(c):04X} = {repr(c)}")
