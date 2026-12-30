"""Data constants of atomworks.constants / atomworks.enums (values only, generated from a scratch env by
~/fj-io-bench/rfd4/gen_aw_constants.py; no code)."""
from __future__ import annotations

nan = float("nan")
inf = float("inf")

AA_LIKE_CHEM_TYPES = frozenset(['D-BETA-PEPTIDE, C-GAMMA LINKING', 'D-GAMMA-PEPTIDE, C-DELTA LINKING', 'D-PEPTIDE COOH CARBOXY TERMINUS', 'D-PEPTIDE LINKING', 'D-PEPTIDE NH3 AMINO TERMINUS', 'L-BETA-PEPTIDE, C-GAMMA LINKING', 'L-GAMMA-PEPTIDE, C-DELTA LINKING', 'L-PEPTIDE COOH CARBOXY TERMINUS', 'L-PEPTIDE LINKING', 'L-PEPTIDE NH3 AMINO TERMINUS', 'PEPTIDE LINKING', 'PEPTIDE-LIKE'])
AA_OR_NA_CHEM_COMP_TYPES = frozenset(['D-BETA-PEPTIDE, C-GAMMA LINKING', 'D-GAMMA-PEPTIDE, C-DELTA LINKING', 'D-PEPTIDE COOH CARBOXY TERMINUS', 'D-PEPTIDE LINKING', 'D-PEPTIDE NH3 AMINO TERMINUS', 'DNA LINKING', 'DNA OH 3 PRIME TERMINUS', 'DNA OH 5 PRIME TERMINUS', 'L-BETA-PEPTIDE, C-GAMMA LINKING', 'L-DNA LINKING', 'L-GAMMA-PEPTIDE, C-DELTA LINKING', 'L-PEPTIDE COOH CARBOXY TERMINUS', 'L-PEPTIDE LINKING', 'L-PEPTIDE NH3 AMINO TERMINUS', 'L-RNA LINKING', 'PEPTIDE LINKING', 'PEPTIDE-LIKE', 'RNA LINKING', 'RNA OH 3 PRIME TERMINUS', 'RNA OH 5 PRIME TERMINUS'])
AF3_EXCLUDED_LIGANDS = ['144', '15P', '1PE', '2F2', '2JC', '3HR', '3SY', '7N5', '7PE', '9JE', 'AAE', 'ABA', 'ACE', 'ACN', 'ACT', 'ACY', 'AZI', 'BAM', 'BCN', 'BCT', 'BDN', 'BEN', 'BME', 'BO3', 'BTB', 'BTC', 'BU1', 'C8E', 'CAD', 'CAQ', 'CBM', 'CCN', 'CIT', 'CL', 'CLR', 'CM', 'CMO', 'CO3', 'CPT', 'CXS', 'D10', 'DEP', 'DIO', 'DMS', 'DN', 'DOD', 'DOX', 'EDO', 'EEE', 'EGL', 'EOH', 'EOX', 'EPE', 'ETF', 'FCY', 'FJO', 'FLC', 'FMT', 'FW5', 'GOL', 'GSH', 'GTT', 'GYF', 'HED', 'IHP', 'IHS', 'IMD', 'IOD', 'IPA', 'IPH', 'LDA', 'MB3', 'MEG', 'MES', 'MLA', 'MLI', 'MOH', 'MPD', 'MRD', 'MSE', 'MYR', 'N', 'NA', 'NH2', 'NH4', 'NHE', 'NO3', 'O4B', 'OHE', 'OLA', 'OLC', 'OMB', 'OME', 'OXA', 'P6G', 'PE3', 'PE4', 'PEG', 'PEO', 'PEP', 'PG0', 'PG4', 'PGE', 'PGR', 'PLM', 'PO4', 'POL', 'POP', 'PVO', 'SAR', 'SCN', 'SEO', 'SIN', 'SO4', 'SPD', 'SPM', 'SR', 'STE', 'STO', 'STU', 'TAR', 'TBU', 'TME', 'TRS', 'UNK', 'UNL', 'UNX', 'UPL', 'URE']
AF3_EXCLUDED_LIGANDS_REGEX = '(?:^|,)\\s*(?:144|15P|1PE|2F2|2JC|3HR|3SY|7N5|7PE|9JE|AAE|ABA|ACE|ACN|ACT|ACY|AZI|BAM|BCN|BCT|BDN|BEN|BME|BO3|BTB|BTC|BU1|C8E|CAD|CAQ|CBM|CCN|CIT|CL|CLR|CM|CMO|CO3|CPT|CXS|D10|DEP|DIO|DMS|DN|DOD|DOX|EDO|EEE|EGL|EOH|EOX|EPE|ETF|FCY|FJO|FLC|FMT|FW5|GOL|GSH|GTT|GYF|HED|IHP|IHS|IMD|IOD|IPA|IPH|LDA|MB3|MEG|MES|MLA|MLI|MOH|MPD|MRD|MSE|MYR|N|NA|NH2|NH4|NHE|NO3|O4B|OHE|OLA|OLC|OMB|OME|OXA|P6G|PE3|PE4|PEG|PEO|PEP|PG0|PG4|PGE|PGR|PLM|PO4|POL|POP|PVO|SAR|SCN|SEO|SIN|SO4|SPD|SPM|SR|STE|STO|STU|TAR|TBU|TME|TRS|UNK|UNL|UNX|UPL|URE)\\s*(?:,|$)'
ALLOW_BIOTITE_CCD = True
ALTLOC_DEFAULT_IDS = ('.', '?', ' ', '')
ATOMIC_NUMBER_TO_ELEMENT = {1: 'H', 2: 'HE', 3: 'LI', 4: 'BE', 5: 'B', 6: 'C', 7: 'N', 8: 'O', 9: 'F', 10: 'NE', 11: 'NA', 12: 'MG', 13: 'AL', 14: 'SI', 15: 'P', 16: 'S', 17: 'CL', 18: 'AR', 19: 'K', 20: 'CA', 21: 'SC', 22: 'TI', 23: 'V', 24: 'CR', 25: 'MN', 26: 'FE', 27: 'CO', 28: 'NI', 29: 'CU', 30: 'ZN', 31: 'GA', 32: 'GE', 33: 'AS', 34: 'SE', 35: 'BR', 36: 'KR', 37: 'RB', 38: 'SR', 39: 'Y', 40: 'ZR', 41: 'NB', 42: 'MO', 43: 'TC', 44: 'RU', 45: 'RH', 46: 'PD', 47: 'AG', 48: 'CD', 49: 'IN', 50: 'SN', 51: 'SB', 52: 'TE', 53: 'I', 54: 'XE', 55: 'CS', 56: 'BA', 57: 'LA', 58: 'CE', 59: 'PR', 60: 'ND', 61: 'PM', 62: 'SM', 63: 'EU', 64: 'GD', 65: 'TB', 66: 'DY', 67: 'HO', 68: 'ER', 69: 'TM', 70: 'YB', 71: 'LU', 72: 'HF', 73: 'TA', 74: 'W', 75: 'RE', 76: 'OS', 77: 'IR', 78: 'PT', 79: 'AU', 80: 'HG', 81: 'TL', 82: 'PB', 83: 'BI', 84: 'PO', 85: 'AT', 86: 'RN', 87: 'FR', 88: 'RA', 89: 'AC', 90: 'TH', 91: 'PA', 92: 'U', 93: 'NP', 94: 'PU', 95: 'AM', 96: 'CM', 97: 'BK', 98: 'CF', 99: 'ES', 100: 'FM', 101: 'MD', 102: 'NO', 103: 'LR', 104: 'RF', 105: 'DB', 106: 'SG', 107: 'BH', 108: 'HS', 109: 'MT', 110: 'DS', 111: 'RG', 112: 'CN', 113: 'NH', 114: 'FL', 115: 'MC', 116: 'LV', 117: 'TS', 118: 'OG', 0: 'X', '1': 'H', '2': 'HE', '3': 'LI', '4': 'BE', '5': 'B', '6': 'C', '7': 'N', '8': 'O', '9': 'F', '10': 'NE', '11': 'NA', '12': 'MG', '13': 'AL', '14': 'SI', '15': 'P', '16': 'S', '17': 'CL', '18': 'AR', '19': 'K', '20': 'CA', '21': 'SC', '22': 'TI', '23': 'V', '24': 'CR', '25': 'MN', '26': 'FE', '27': 'CO', '28': 'NI', '29': 'CU', '30': 'ZN', '31': 'GA', '32': 'GE', '33': 'AS', '34': 'SE', '35': 'BR', '36': 'KR', '37': 'RB', '38': 'SR', '39': 'Y', '40': 'ZR', '41': 'NB', '42': 'MO', '43': 'TC', '44': 'RU', '45': 'RH', '46': 'PD', '47': 'AG', '48': 'CD', '49': 'IN', '50': 'SN', '51': 'SB', '52': 'TE', '53': 'I', '54': 'XE', '55': 'CS', '56': 'BA', '57': 'LA', '58': 'CE', '59': 'PR', '60': 'ND', '61': 'PM', '62': 'SM', '63': 'EU', '64': 'GD', '65': 'TB', '66': 'DY', '67': 'HO', '68': 'ER', '69': 'TM', '70': 'YB', '71': 'LU', '72': 'HF', '73': 'TA', '74': 'W', '75': 'RE', '76': 'OS', '77': 'IR', '78': 'PT', '79': 'AU', '80': 'HG', '81': 'TL', '82': 'PB', '83': 'BI', '84': 'PO', '85': 'AT', '86': 'RN', '87': 'FR', '88': 'RA', '89': 'AC', '90': 'TH', '91': 'PA', '92': 'U', '93': 'NP', '94': 'PU', '95': 'AM', '96': 'CM', '97': 'BK', '98': 'CF', '99': 'ES', '100': 'FM', '101': 'MD', '102': 'NO', '103': 'LR', '104': 'RF', '105': 'DB', '106': 'SG', '107': 'BH', '108': 'HS', '109': 'MT', '110': 'DS', '111': 'RG', '112': 'CN', '113': 'NH', '114': 'FL', '115': 'MC', '116': 'LV', '117': 'TS', '118': 'OG', '0': 'X'}
ATOMWORKS_COMMON_ANNOTATIONS = ('atom_name', 'element', 'atom_id', 'altloc_id', 'charge', 'occupancy', 'b_factor', 'atomic_number', 'res_id', 'res_name', 'hetero', 'ins_code', 'label_alt_id', 'chain_id', 'chain_iid', 'chain_entity', 'chain_type', 'is_polymer', 'pn_unit_id', 'pn_unit_iid', 'pn_unit_entity', 'molecule_id', 'molecule_iid', 'molecule_entity', 'transformation_id')
ATOM_LEVEL_ANNOTATIONS = ('atom_name', 'element', 'atom_id', 'altloc_id', 'charge', 'occupancy', 'b_factor', 'atomic_number')
BIOTITE_BOND_TYPE_TO_BOND_ORDER = {'ANY': 1, 'SINGLE': 1, 'DOUBLE': 2, 'TRIPLE': 3, 'QUADRUPLE': 4, 'AROMATIC_SINGLE': 1, 'AROMATIC_DOUBLE': 2, 'AROMATIC_TRIPLE': 3, 'COORDINATION': 0}
BIOTITE_COMMON_OPTIONAL_ANNOTATIONS = ('atom_id', 'charge', 'occupancy', 'b_factor')
BIOTITE_DEFAULT_ANNOTATIONS = ('chain_id', 'res_id', 'res_name', 'atom_name', 'hetero', 'element')
BOND_DISTANCE_THRESHOLD_CHNO = 1.7
BOND_DISTANCE_THRESHOLD_CHNOPS = 2.4
BOND_DISTANCE_THRESHOLD_OTHER = 3.6
CARBOHYDRATE_D_CHEM_TYPES = frozenset(['D-SACCHARIDE', 'D-SACCHARIDE, ALPHA LINKING', 'D-SACCHARIDE, BETA LINKING'])
CARBOHYDRATE_LIKE_CHEM_TYPES = frozenset(['D-SACCHARIDE', 'D-SACCHARIDE, ALPHA LINKING', 'D-SACCHARIDE, BETA LINKING', 'L-SACCHARIDE', 'L-SACCHARIDE, ALPHA LINKING', 'L-SACCHARIDE, BETA LINKING', 'SACCHARIDE'])
CARBOHYDRATE_L_CHEM_TYPES = frozenset(['L-SACCHARIDE', 'L-SACCHARIDE, ALPHA LINKING', 'L-SACCHARIDE, BETA LINKING'])
CCD_MIRROR_PATH = None
CCD_POLYMERIZATION_ATOM_OVERRIDES = {'TSP': ("S3'", 'P'), 'US1': ('S', 'P'), 'C42': ('N', 'P'), 'TCP': ("O3'", 'CP'), 'TFT': ('O2T', 'P'), '3DA': ("O2'", 'P'), '8RJ': ('O2G', 'P'), '4DG': (None, 'P'), 'AEA': ('C5', 'N1'), 'WCM': ('C14', 'N5'), '2AD': ("O3'", 'N')}
CHAIN_LEVEL_ANNOTATIONS = ('chain_id', 'chain_iid', 'chain_entity', 'chain_type', 'is_polymer')
CHEM_COMP_TYPES = ('D-BETA-PEPTIDE, C-GAMMA LINKING', 'D-GAMMA-PEPTIDE, C-DELTA LINKING', 'D-PEPTIDE COOH CARBOXY TERMINUS', 'D-PEPTIDE NH3 AMINO TERMINUS', 'D-PEPTIDE LINKING', 'D-SACCHARIDE', 'D-SACCHARIDE, ALPHA LINKING', 'D-SACCHARIDE, BETA LINKING', 'DNA OH 3 PRIME TERMINUS', 'DNA OH 5 PRIME TERMINUS', 'DNA LINKING', 'L-DNA LINKING', 'L-RNA LINKING', 'L-BETA-PEPTIDE, C-GAMMA LINKING', 'L-GAMMA-PEPTIDE, C-DELTA LINKING', 'L-PEPTIDE COOH CARBOXY TERMINUS', 'L-PEPTIDE NH3 AMINO TERMINUS', 'L-PEPTIDE LINKING', 'L-SACCHARIDE', 'L-SACCHARIDE, ALPHA LINKING', 'L-SACCHARIDE, BETA LINKING', 'RNA OH 3 PRIME TERMINUS', 'RNA OH 5 PRIME TERMINUS', 'RNA LINKING', 'NON-POLYMER', 'OTHER', 'PEPTIDE LINKING', 'PEPTIDE-LIKE', 'SACCHARIDE')
CHEM_TYPE_POLYMERIZATION_ATOMS = {'PEPTIDE LINKING': ('C', 'N'), 'L-PEPTIDE LINKING': ('C', 'N'), 'D-PEPTIDE LINKING': ('C', 'N'), 'L-BETA-PEPTIDE, C-GAMMA LINKING': ('CG', 'N'), 'D-BETA-PEPTIDE, C-GAMMA LINKING': ('CG', 'N'), 'L-GAMMA-PEPTIDE, C-DELTA LINKING': ('CD', 'N'), 'D-GAMMA-PEPTIDE, C-DELTA LINKING': ('CD', 'N'), 'DNA LINKING': ("O3'", 'P'), 'L-DNA LINKING': ("O3'", 'P'), 'RNA LINKING': ("O3'", 'P'), 'L-RNA LINKING': ("O3'", 'P')}
CHNOPS_ELEMENTS = frozenset(['C', 'H', 'N', 'O', 'P', 'S'])
CHNO_ELEMENTS = frozenset(['C', 'H', 'N', 'O'])
CRYSTALLIZATION_AIDS = ['SO4', 'GOL', 'EDO', 'PO4', 'ACT', 'PEG', 'DMS', 'TRS', 'PGE', 'PG4', 'FMT', 'EPE', 'MPD', 'MES', 'CD', 'IOD']
DEFAULT_ALTLOC_ID = '.'
DEFAULT_B_FACTOR = nan
DEFAULT_CCD_ANNOTATIONS = ('charge', 'stereo', 'is_aromatic', 'is_leaving_atom', 'is_backbone_atom', 'is_n_terminal_atom', 'is_c_terminal_atom', 'nhyd')
DEFAULT_CHARGE = 0
DEFAULT_INS_CODE = ''
DEFAULT_OCCUPANCY = 0.0
DEFAULT_VALENCE = {'H': 1, 'C': 4, 'N': 3, 'O': 2, 'F': 1, 'Cl': 1, 'Br': 1, 'B': 3}
DICT_THREE_TO_ONE = {'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L', 'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R', 'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y', 'ASX': 'B', 'GLX': 'Z', 'UNK': 'X', ' * ': '*'}
DNA_BACKBONE_ATOM_NAMES = ('P', 'OP1', 'OP2', "O5'", "C5'", "C4'", "C3'", "C2'", "C1'", "O4'", "O3'")
DNA_LIKE_CHEM_TYPES = frozenset(['DNA LINKING', 'DNA OH 3 PRIME TERMINUS', 'DNA OH 5 PRIME TERMINUS', 'L-DNA LINKING'])
DO_NOT_MATCH_CCD = frozenset(['DOD', 'HOH', 'UNL'])
ELEMENT_NAME_TO_ATOMIC_NUMBER = {'H': 1, 'HE': 2, 'LI': 3, 'BE': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'NE': 10, 'NA': 11, 'MG': 12, 'AL': 13, 'SI': 14, 'P': 15, 'S': 16, 'CL': 17, 'AR': 18, 'K': 19, 'CA': 20, 'SC': 21, 'TI': 22, 'V': 23, 'CR': 24, 'MN': 25, 'FE': 26, 'CO': 27, 'NI': 28, 'CU': 29, 'ZN': 30, 'GA': 31, 'GE': 32, 'AS': 33, 'SE': 34, 'BR': 35, 'KR': 36, 'RB': 37, 'SR': 38, 'Y': 39, 'ZR': 40, 'NB': 41, 'MO': 42, 'TC': 43, 'RU': 44, 'RH': 45, 'PD': 46, 'AG': 47, 'CD': 48, 'IN': 49, 'SN': 50, 'SB': 51, 'TE': 52, 'I': 53, 'XE': 54, 'CS': 55, 'BA': 56, 'LA': 57, 'CE': 58, 'PR': 59, 'ND': 60, 'PM': 61, 'SM': 62, 'EU': 63, 'GD': 64, 'TB': 65, 'DY': 66, 'HO': 67, 'ER': 68, 'TM': 69, 'YB': 70, 'LU': 71, 'HF': 72, 'TA': 73, 'W': 74, 'RE': 75, 'OS': 76, 'IR': 77, 'PT': 78, 'AU': 79, 'HG': 80, 'TL': 81, 'PB': 82, 'BI': 83, 'PO': 84, 'AT': 85, 'RN': 86, 'FR': 87, 'RA': 88, 'AC': 89, 'TH': 90, 'PA': 91, 'U': 92, 'NP': 93, 'PU': 94, 'AM': 95, 'CM': 96, 'BK': 97, 'CF': 98, 'ES': 99, 'FM': 100, 'MD': 101, 'NO': 102, 'LR': 103, 'RF': 104, 'DB': 105, 'SG': 106, 'BH': 107, 'HS': 108, 'MT': 109, 'DS': 110, 'RG': 111, 'CN': 112, 'NH': 113, 'FL': 114, 'MC': 115, 'LV': 116, 'TS': 117, 'OG': 118, 'X': 0}
GAP = '<G>'
GAP_ONE_LETTER = '-'
HYDROGEN_LIKE_SYMBOLS = ('H', 'H2', 'D', 'T')
LIGAND_LIKE_CHEM_TYPES = frozenset(['NON-POLYMER', 'OTHER'])
MASKED = '<M>'
MASK_LIKE_CHEM_TYPES = frozenset(['MASK'])
MAX_CHEM_TYPE_LENGTH = 32
METAL_ELEMENTS = frozenset(['AC', 'AG', 'AL', 'AM', 'AU', 'BA', 'BE', 'BI', 'BK', 'CA', 'CD', 'CE', 'CF', 'CM', 'CO', 'CR', 'CS', 'CU', 'DY', 'ER', 'ES', 'EU', 'FE', 'FM', 'FR', 'GA', 'GD', 'HF', 'HG', 'HO', 'IN', 'IR', 'K', 'LA', 'LI', 'LR', 'LU', 'MD', 'MG', 'MN', 'MO', 'NA', 'NB', 'ND', 'NI', 'NO', 'NP', 'OS', 'PA', 'PB', 'PD', 'PM', 'PR', 'PT', 'PU', 'RA', 'RB', 'RE', 'RH', 'RU', 'SC', 'SM', 'SN', 'SR', 'TA', 'TB', 'TC', 'TH', 'TI', 'TL', 'TM', 'U', 'V', 'W', 'Y', 'YB', 'ZN', 'ZR'])
MOLECULE_LEVEL_ANNOTATIONS = ('molecule_id', 'molecule_iid', 'molecule_entity')
NA_LIKE_CHEM_TYPES = frozenset(['DNA LINKING', 'DNA OH 3 PRIME TERMINUS', 'DNA OH 5 PRIME TERMINUS', 'L-DNA LINKING', 'L-RNA LINKING', 'RNA LINKING', 'RNA OH 3 PRIME TERMINUS', 'RNA OH 5 PRIME TERMINUS'])
NA_VALUES = ['', ' ', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan', '1.#IND', '1.#QNAN', '<NA>', 'N/A', 'NULL', 'NaN', 'None', 'n/a', 'nan', 'null']
NUCLEIC_ACID_BACKBONE_ATOM_NAMES = ("C1'", "C2'", "C3'", "C4'", "C5'", "O2'", "O3'", "O4'", "O5'", 'OP1', 'OP2', 'P')
NUCLEIC_ACID_FRAME_ATOM_NAMES = ("C1'", "C3'", "C4'")
PDB_ISOTOPE_SYMBOL_TO_ELEMENT_SYMBOL = {'D': 'H', 'T': 'H'}
PDB_MIRROR_PATH = None
PEPTIDE_MAX_RESIDUES = 16
PN_UNIT_LEVEL_ANNOTATIONS = ('pn_unit_id', 'pn_unit_iid', 'pn_unit_entity')
POLYPEPTIDE_D_CHEM_TYPES = frozenset(['D-BETA-PEPTIDE, C-GAMMA LINKING', 'D-GAMMA-PEPTIDE, C-DELTA LINKING', 'D-PEPTIDE COOH CARBOXY TERMINUS', 'D-PEPTIDE LINKING', 'D-PEPTIDE NH3 AMINO TERMINUS'])
POLYPEPTIDE_L_CHEM_TYPES = frozenset(['L-BETA-PEPTIDE, C-GAMMA LINKING', 'L-GAMMA-PEPTIDE, C-DELTA LINKING', 'L-PEPTIDE COOH CARBOXY TERMINUS', 'L-PEPTIDE LINKING', 'L-PEPTIDE NH3 AMINO TERMINUS'])
PROTEIN_BACKBONE_ATOM_NAMES = ('N', 'CA', 'C', 'O', 'OXT')
PROTEIN_FRAME_ATOM_NAMES = ('N', 'CA', 'C')
RESIDUE_LEVEL_ANNOTATIONS = ('res_id', 'res_name', 'hetero', 'ins_code', 'label_alt_id')
RNA_BACKBONE_ATOM_NAMES = ('P', 'OP1', 'OP2', "O5'", "C5'", "C4'", "C3'", "C2'", "C1'", "O4'", "O3'", "O2'")
RNA_LIKE_CHEM_TYPES = frozenset(['L-RNA LINKING', 'RNA LINKING', 'RNA OH 3 PRIME TERMINUS', 'RNA OH 5 PRIME TERMINUS'])
STANDARD_AA = ('ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL')
STANDARD_AA_ONE_LETTER = ('A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V')
STANDARD_AA_TIP_ATOM_NAMES = {'ALA': ['CB'], 'ARG': ['NH1', 'NH2'], 'ASN': ['OD1', 'ND2'], 'ASP': ['OD1', 'OD2'], 'CYS': ['SG'], 'GLN': ['OE1', 'NE2'], 'GLU': ['OE1', 'OE2'], 'GLY': ['CA'], 'HIS': ['CE1', 'NE2'], 'ILE': ['CD1'], 'LEU': ['CD1', 'CD2'], 'LYS': ['NZ'], 'MET': ['CE'], 'PHE': ['CZ'], 'PRO': ['CD', 'CG'], 'SER': ['OG'], 'THR': ['OG1', 'CG2'], 'TRP': ['CH2'], 'TYR': ['OH'], 'VAL': ['CG1', 'CG2']}
STANDARD_AND_UNKNOWN_AA = ('ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL', 'UNK')
STANDARD_AND_UNKNOWN_DNA = ('DA', 'DC', 'DG', 'DT', 'DN')
STANDARD_AND_UNKNOWN_POLYMER_RESIDUES = ('ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL', 'A', 'C', 'G', 'U', 'DA', 'DC', 'DG', 'DT', 'UNK', 'N', 'DN')
STANDARD_AND_UNKNOWN_RNA = ('A', 'C', 'G', 'U', 'N')
STANDARD_CIF_ANNOTATIONS = frozenset(['altloc_id', 'atom_id', 'atom_name', 'b_factor', 'chain_id', 'charge', 'element', 'hetero', 'ins_code', 'occupancy', 'res_id', 'res_name'])
STANDARD_DNA = ('DA', 'DC', 'DG', 'DT')
STANDARD_DNA_ONE_LETTER = ('A', 'C', 'G', 'T')
STANDARD_NA = ('A', 'C', 'G', 'U', 'DA', 'DC', 'DG', 'DT')
STANDARD_POLYMER_RESIDUES = ('ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL', 'A', 'C', 'G', 'U', 'DA', 'DC', 'DG', 'DT')
STANDARD_PURINE_RESIDUES = ('A', 'G', 'DA', 'DG')
STANDARD_PYRIMIDINE_RESIDUES = ('C', 'U', 'DC', 'DT')
STANDARD_RNA = ('A', 'C', 'G', 'U')
STRUCT_CONN_BOND_ORDER_TO_INT = {'sing': 1, 'doub': 2, 'trip': 3, 'quad': 4}
STRUCT_CONN_BOND_TYPES = frozenset(['covale', 'disulf', 'metalc'])
TRANSFORMATION_LEVEL_ANNOTATIONS = ('transformation_id',)
UNKNOWN_AA = 'UNK'
UNKNOWN_ATOM = 'UNX'
UNKNOWN_ATOMIC_NUMBER = 0
UNKNOWN_ATOM_NAME = 'UNK'
UNKNOWN_COORD_VALUE = nan
UNKNOWN_DNA = 'DN'
UNKNOWN_ELEMENT = 'X'
UNKNOWN_LIGAND = 'UNL'
UNKNOWN_POLYMER_RESIDUES = ('UNK', 'N', 'DN')
UNKNOWN_RNA = 'N'
WATER_LIKE_CCDS = ('HOH', 'DOD')

CHAINTYPE_MEMBERS = [('CYCLIC_PSEUDO_PEPTIDE', 0), ('OTHER_POLYMER', 1), ('PEPTIDE_NUCLEIC_ACID', 2), ('DNA', 3), ('DNA_RNA_HYBRID', 4), ('POLYPEPTIDE_D', 5), ('POLYPEPTIDE_L', 6), ('RNA', 7), ('BRANCHED', 10), ('MACROLIDE', 11), ('NON_POLYMER', 8), ('WATER', 9)]

CHIRALTYPE_MEMBERS = [('NOT_CHIRAL', 0), ('TETRAHEDRAL_CW', 1), ('TETRAHEDRAL_CCW', 2), ('OTHER', 3), ('TETRAHEDRAL', 4), ('ALLENE', 5), ('SQUARE_PLANAR', 6), ('TRIGONAL_BIPYRAMIDAL', 7), ('OCTAHEDRAL', 8)]

GROUNDTRUTHCONFORMERPOLICY_MEMBERS = [('REPLACE', 1), ('ADD', 2), ('FALLBACK', 3), ('IGNORE', 4)]

HYDROGENPOLICY_MEMBERS = [('KEEP', 'keep'), ('REMOVE', 'remove'), ('INFER', 'infer')]

MSAFILEEXTENSION_MEMBERS = [('A3M', '.a3m'), ('A3M_GZ', '.a3m.gz'), ('A3M_ZST', '.a3m.zst'), ('AFA', '.afa'), ('AFA_GZ', '.afa.gz'), ('AFA_ZST', '.afa.zst')]

CHAIN_TYPE_INFO = {'POLYMERS': ['CYCLIC_PSEUDO_PEPTIDE', 'OTHER_POLYMER', 'PEPTIDE_NUCLEIC_ACID', 'DNA', 'DNA_RNA_HYBRID', 'POLYPEPTIDE_D', 'POLYPEPTIDE_L', 'RNA'], 'NON_POLYMERS': ['BRANCHED', 'MACROLIDE', 'NON_POLYMER', 'WATER'], 'PROTEINS': ['POLYPEPTIDE_D', 'POLYPEPTIDE_L', 'CYCLIC_PSEUDO_PEPTIDE'], 'NUCLEIC_ACIDS': ['DNA', 'RNA', 'DNA_RNA_HYBRID'], 'ENUM_TO_STRING': ['CYCLIC_PSEUDO_PEPTIDE', 'OTHER_POLYMER', 'PEPTIDE_NUCLEIC_ACID', 'DNA', 'DNA_RNA_HYBRID', 'POLYPEPTIDE_D', 'POLYPEPTIDE_L', 'RNA', 'BRANCHED', 'MACROLIDE', 'NON_POLYMER', 'WATER'], 'ENUM_TO_MMCIF_STRING': ['CYCLIC_PSEUDO_PEPTIDE', 'OTHER_POLYMER', 'PEPTIDE_NUCLEIC_ACID', 'DNA', 'DNA_RNA_HYBRID', 'POLYPEPTIDE_D', 'POLYPEPTIDE_L', 'RNA', 'BRANCHED', 'MACROLIDE', 'NON_POLYMER', 'WATER'], 'VALID_CHEM_COMP_TYPES': ['CYCLIC_PSEUDO_PEPTIDE', 'PEPTIDE_NUCLEIC_ACID', 'DNA', 'DNA_RNA_HYBRID', 'POLYPEPTIDE_D', 'POLYPEPTIDE_L', 'RNA'], 'ATOMS_AT_POLYMER_BOND': ['POLYPEPTIDE_D', 'POLYPEPTIDE_L', 'CYCLIC_PSEUDO_PEPTIDE', 'RNA', 'DNA', 'DNA_RNA_HYBRID']}
