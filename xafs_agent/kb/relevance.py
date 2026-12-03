"""Separate material compatibility and lexical evidence from ranking scores."""
import re

from .bm25 import tokenize

ELEMENTS = set('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og'.split())
NAMES = {'copper': 'Cu', 'iron': 'Fe', 'nickel': 'Ni', 'cobalt': 'Co',
         'zinc': 'Zn', 'manganese': 'Mn', 'uranium': 'U', 'uranyl': 'U',
         'cerium': 'Ce', 'gadolinium': 'Gd', 'arsenic': 'As', 'lithium': 'Li'}
GENERIC = set('exafs xafs xanes first second third shell shells coordination bond bonds length number metal oxygen nitrogen oxide atoms angstrom nm ev spectrum spectra sample material materials'.split())


def _formula_symbols(token):
    """Accept whole case-sensitive chemical tokens, never a prefix of prose.

    'UNVERIFIED' must not count as uranium merely because U precedes N;
    likewise 'in-plane' is not an In-ligand formula and K-edge is a shell
    label, not evidence that the absorber is potassium.
    """
    pieces = re.findall(r'([A-Z][a-z]?)(\d*)', token)
    if not pieces or ''.join(s+n for s,n in pieces) != token:
        return set()
    symbols = {s for s,_ in pieces}
    return symbols if symbols <= ELEMENTS else set()


def material_centers(query):
    centers = set()
    for left, right in re.findall(r'\b([A-Za-z]{1,2})[-–]([A-Za-z][A-Za-z0-9]*)', query):
        if left in ELEMENTS and _formula_symbols(right):
            centers.add(left)
    for word in re.findall(r'[A-Za-z]+', query):
        if len(word) > 1 and word in ELEMENTS:
            centers.add(word)
        if word.lower() in NAMES:
            centers.add(NAMES[word.lower()])
    if '铀' in query:
        centers.add('U')
    return centers


def compatible_material(query, content, *, methods=False):
    if methods and (set(tokenize(query)) & {'oxidation', 'limitations', 'degeneracy',
            'calibration', 'uncertainty', 'provenance', 's02', 'resolution', 'background'}):
        return True  # explicitly requested method rules may apply across materials
    words = set(tokenize(content))
    # Mixed sample labels and ligand abbreviations may not be complete
    # chemical formulae (for example L5M2Co or PPh4Br). The query parser
    # still finds their trailing elements. Accept that evidence only when
    # the entire case-sensitive label occurs in both query and content.
    label_pattern=r'(?<![A-Za-z0-9])[A-Z][A-Za-z0-9]*'
    shared=set(re.findall(label_pattern,query)) & set(re.findall(label_pattern,content))
    label_centers=set()
    for label in shared:
        if re.search(r'\d',label) and not _formula_symbols(label):
            label_centers.update(material_centers(label))
    for symbol in material_centers(query):
        aliases = {k for k, v in NAMES.items() if v == symbol}
        formula = any(symbol in _formula_symbols(token)
                      for token in re.findall(r'(?<![A-Za-z])[A-Za-z][A-Za-z0-9]*', content))
        # Preserve chemical case: CE means counter electrode, not cerium Ce;
        # PDF fragments such as 'surfa ce' are not element evidence either.
        if not (aliases & words) and not formula and symbol not in label_centers:
            return False
    return True


def lexical_evidence(query, content, *, methods=False):
    terms = set(tokenize(query)) - GENERIC
    # A deliberately generic methods query can still retrieve methods. When
    # specific terms exist, generic EXAFS vocabulary alone is insufficient.
    if not terms:
        terms = set(tokenize(query))
    required = min(2, len(terms))
    if methods and set(tokenize(query)) & {'oxidation', 'limitations', 'degeneracy',
            'calibration', 'uncertainty', 'provenance', 's02', 'resolution', 'background'}:
        required = min(1, len(terms))
    return bool(terms) and len(terms & set(tokenize(content))) >= required and compatible_material(query, content, methods=methods)
