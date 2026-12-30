"""
Clock tables and the minute permutation, forward (perm) and back (inverse_perm).

Mirrors web/index.html; vectors.json (made from the page) keeps the two in step.
Decoding of noisy readings lives in decoder.py.
"""

# The ordering dictionary defines which cell combinations are valid for each second.
# Each second maps to a list of valid combinations.
# The perm() function selects which combination to use based on the minute identifier k.
ORDERING = {
    0: [[1, 2, 4, 6, 12, 15, 20], []],
    1: [[1]],
    2: [[2]],
    3: [[1, 2]],
    4: [[4]],
    5: [[1, 4]],
    6: [[6], [2, 4]],
    7: [[1, 6], [1, 2, 4]],
    8: [[2, 6]],
    9: [[1, 2, 6]],
    10: [[4, 6]],
    11: [[1, 4, 6]],
    12: [[12], [2, 4, 6]],
    13: [[1, 12], [1, 2, 4, 6]],
    14: [[2, 12]],
    15: [[15], [1, 2, 12]],
    16: [[1, 15], [4, 12]],
    17: [[2, 15], [1, 4, 12]],
    18: [[1, 2, 15], [6, 12], [2, 4, 12]],
    19: [[4, 15], [1, 6, 12], [1, 2, 4, 12]],
    20: [[20], [1, 4, 15], [2, 6, 12]],
    21: [[1, 20], [6, 15], [2, 4, 15], [1, 2, 6, 12]],
    22: [[2, 20], [1, 6, 15], [1, 2, 4, 15], [4, 6, 12]],
    23: [[1, 2, 20], [2, 6, 15], [1, 4, 6, 12]],
    24: [[4, 20], [1, 2, 6, 15], [2, 4, 6, 12]],
    25: [[1, 4, 20], [4, 6, 15], [1, 2, 4, 6, 12]],
    26: [[6, 20], [2, 4, 20], [1, 4, 6, 15]],
    27: [[1, 6, 20], [1, 2, 4, 20], [12, 15], [2, 4, 6, 15]],
    28: [[1, 12, 15], [2, 6, 20], [1, 2, 4, 6, 15]],
    29: [[1, 2, 6, 20], [2, 12, 15]],
    30: [[1, 2, 12, 15], [4, 6, 20]],
    31: [[1, 4, 6, 20], [4, 12, 15]],
    32: [[12, 20], [1, 4, 12, 15], [2, 4, 6, 20]],
    33: [[1, 12, 20], [1, 2, 4, 6, 20], [6, 12, 15], [2, 4, 12, 15]],
    34: [[2, 12, 20], [1, 6, 12, 15], [1, 2, 4, 12, 15]],
    35: [[15, 20], [1, 2, 12, 20], [2, 6, 12, 15]],
    36: [[1, 15, 20], [4, 12, 20], [1, 2, 6, 12, 15]],
    37: [[2, 15, 20], [1, 4, 12, 20], [4, 6, 12, 15]],
    38: [[1, 2, 15, 20], [6, 12, 20], [2, 4, 12, 20], [1, 4, 6, 12, 15]],
    39: [[4, 15, 20], [1, 6, 12, 20], [1, 2, 4, 12, 20], [2, 4, 6, 12, 15]],
    40: [[1, 4, 15, 20], [2, 6, 12, 20], [1, 2, 4, 6, 12, 15]],
    41: [[6, 15, 20], [2, 4, 15, 20], [1, 2, 6, 12, 20]],
    42: [[1, 6, 15, 20], [1, 2, 4, 15, 20], [4, 6, 12, 20]],
    43: [[2, 6, 15, 20], [1, 4, 6, 12, 20]],
    44: [[1, 2, 6, 15, 20], [2, 4, 6, 12, 20]],
    45: [[4, 6, 15, 20], [1, 2, 4, 6, 12, 20]],
    46: [[1, 4, 6, 15, 20]],
    47: [[12, 15, 20], [2, 4, 6, 15, 20]],
    48: [[1, 12, 15, 20], [1, 2, 4, 6, 15, 20]],
    49: [[2, 12, 15, 20]],
    50: [[1, 2, 12, 15, 20]],
    51: [[4, 12, 15, 20]],
    52: [[1, 4, 12, 15, 20]],
    53: [[6, 12, 15, 20], [2, 4, 12, 15, 20]],
    54: [[1, 6, 12, 15, 20], [1, 2, 4, 12, 15, 20]],
    55: [[2, 6, 12, 15, 20]],
    56: [[1, 2, 6, 12, 15, 20]],
    57: [[4, 6, 12, 15, 20]],
    58: [[1, 4, 6, 12, 15, 20]],
    59: [[2, 4, 6, 12, 15, 20]],
}

# Cell values (areas)
CELL_VALUES = [1, 2, 4, 6, 12, 15, 20]

# Cell value to bit index mapping: cell 1 -> bit 0, cell 2 -> bit 1, etc.
CELL_TO_BIT = {1: 0, 2: 1, 4: 2, 6: 3, 12: 4, 15: 5, 20: 6}
BIT_TO_CELL = {0: 1, 1: 2, 2: 4, 3: 6, 4: 12, 5: 15, 6: 20}

# Period of the clock: 2^30 * 3^16 minutes
PERIOD = (1 << 30) * (3 ** 16)  # 46221064723759104

# Constants for bit manipulation
POW_2_30 = 1 << 30  # 1073741824


# ============ Mask/Bitmask Utilities ============

def cells_to_mask(cells):
    """Convert list of cell values to 7-bit mask."""
    mask = 0
    for cell in cells:
        if cell in CELL_TO_BIT:
            mask |= (1 << CELL_TO_BIT[cell])
    return mask


def mask_to_cells(mask):
    """Convert 7-bit mask to list of cell values."""
    cells = []
    for bit, cell in BIT_TO_CELL.items():
        if mask & (1 << bit):
            cells.append(cell)
    return cells


# Precompute valid masks for each second (for fast lookup)
MASKS_FOR_SECOND = {}
for sec in range(60):
    MASKS_FOR_SECOND[sec] = [cells_to_mask(combo) for combo in ORDERING[sec]]


def int_to_base_digits(n, base, width):
    """Convert integer n to list of digits in given base, padded to width."""
    digits = []
    for _ in range(width):
        digits.append(n % base)
        n = n // base
    digits.reverse()
    return digits


def base_digits_to_int(digits, base):
    """Convert list of digits in given base back to integer."""
    result = 0
    for d in digits:
        result = result * base + d
    return result


def perm(k):
    """
    Forward permutation function.

    Given minute identifier k, returns a list of 60 indices.
    Each index selects which combination from ORDERING[second] to display.
    """
    k = k % PERIOD

    # Split k into components:
    # - k3_value: upper part (k // 2^30), represented as 16 base-3 digits
    # - lower 30 bits: split into k2 (18 bits) and k4 (12 bits as 6 pairs)
    k3_value = k // POW_2_30
    lower_30 = k % POW_2_30

    # k3: 16 base-3 digits
    k3 = int_to_base_digits(k3_value, 3, 16)

    # k2: first 18 bits (bits 12-29 of lower_30)
    k2_bits = (lower_30 >> 12) & ((1 << 18) - 1)
    k2 = int_to_base_digits(k2_bits, 2, 18)

    # k4: last 12 bits as 6 pairs (bits 0-11 of lower_30)
    k4_bits = lower_30 & ((1 << 12) - 1)
    k4 = []
    for i in range(6):
        k4.append((k4_bits >> (10 - 2*i)) & 3)

    # Build result by consuming from k2, k3, k4 based on option count
    result = []
    k2_idx = 0
    k3_idx = 0
    k4_idx = 0

    for second in range(60):
        num_options = len(ORDERING[second])
        if num_options == 1:
            result.append(0)
        elif num_options == 2:
            result.append(k2[k2_idx])
            k2_idx += 1
        elif num_options == 3:
            result.append(k3[k3_idx])
            k3_idx += 1
        elif num_options == 4:
            result.append(k4[k4_idx])
            k4_idx += 1

    return result


def get_all_cells_for_minute(k):
    """Get list of 60 cell-sets, one for each second of the minute."""
    indices = perm(k)
    result = []
    for second in range(60):
        idx = indices[second]
        result.append(set(ORDERING[second][idx]))
    return result


def inverse_perm(observed_indices):
    """
    Inverse permutation function.

    Given a list of 60 indices (one per second), reconstruct the minute identifier k.
    Each index indicates which combination from ORDERING[second] was observed.

    Returns k, or None if the indices are invalid.
    """
    # Collect k2, k3, k4 values from the indices
    k2_values = []
    k3_values = []
    k4_values = []

    for second in range(60):
        num_options = len(ORDERING[second])
        idx = observed_indices[second]

        if idx < 0 or idx >= num_options:
            return None  # Invalid index

        if num_options == 1:
            pass  # No information encoded
        elif num_options == 2:
            k2_values.append(idx)
        elif num_options == 3:
            k3_values.append(idx)
        elif num_options == 4:
            k4_values.append(idx)

    # Verify we got the expected counts
    if len(k2_values) != 18 or len(k3_values) != 16 or len(k4_values) != 6:
        return None

    # Reconstruct k3_value from base-3 digits
    k3_value = base_digits_to_int(k3_values, 3)

    # Reconstruct k2_bits from binary digits
    k2_bits = base_digits_to_int(k2_values, 2)

    # Reconstruct k4_bits from pairs
    k4_bits = 0
    for i, val in enumerate(k4_values):
        k4_bits = k4_bits | (val << (10 - 2*i))

    # Combine: lower_30 = (k2_bits << 12) | k4_bits
    lower_30 = (k2_bits << 12) | k4_bits

    # k = k3_value * 2^30 + lower_30
    k = k3_value * POW_2_30 + lower_30

    return k
