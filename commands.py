"""Spoken-command templates and optional ASR error simulation.

Supports Arvind's role (command templates & automatic labels) and Adam's
Whisper evaluation (testing sensitivity to realistic transcription mistakes).
"""

import dataclasses
import numpy as np

# Human-readable referring expressions for scene objects
OBJECT_PHRASES = {
    'red_mug': ('red mug', 'mug'),
    'blue_mug': ('blue mug', 'mug'),
    'green_mug': ('green mug', 'mug'),
    'dark_red_mug': ('dark red mug', 'mug'),
    'red_can': ('red soup can', 'can'),
    'yellow_can': ('yellow can', 'can'),
    'teal_box': ('teal box', 'box'),
    'orange_box': ('orange carton', 'box'),
    'amber_jar': ('amber spice jar', 'jar'),
    'green_jar': ('green jar', 'jar'),
    'white_bowl': ('white bowl', 'bowl'),
    'wooden_bowl': ('wooden bowl', 'bowl'),
    'ceramic_plate': ('ceramic plate', 'plate'),
    'blue_tray': ('blue tray', 'tray'),
    'milk_carton': ('milk carton', 'carton'),
    'espresso_cup': ('espresso cup', 'cup'),
    'cooking_pot': ('cooking pot', 'pot'),
    'pepper_shaker': ('pepper shaker', 'shaker'),
    'electric_kettle': ('electric kettle', 'kettle'),
    'dish_soap': ('dish soap', 'soap'),
    'yellow_sponge': ('yellow sponge', 'sponge'),
    'spice_jar_red': ('red spice jar', 'jar'),
    'spice_jar_green': ('green spice jar', 'jar'),
    'spice_jar_gold': ('gold spice jar', 'jar'),
}

COMMAND_TEMPLATES = (
    'put the {target} {rel} the {dest}',
    'pick up the {target} and place it {rel} the {dest}',
    'move the {target} {rel} the {dest}',
    'please put the {target} {rel} the {dest}',
    'grab the {target} and set it {rel} the {dest}',
)

# Common phonetic / Whisper-style confusions for controlled ASR error tests
PHONETIC_SWAPS = {
    'red': ('read', 'bread', 'head'),
    'mug': ('rug', 'bug', 'jug'),
    'bowl': ('ball', 'pole', 'roll'),
    'can': ('pan', 'fan', 'tan'),
    'blue': ('blew', 'clue'),
    'green': ('grain', 'bean'),
    'jar': ('car', 'bar'),
    'box': ('blocks', 'rocks'),
}


@dataclasses.dataclass(frozen=True)
class CommandSpec:
  """Structured command label paired with every generated episode."""

  text: str
  target_id: str
  target_phrase: str
  dest_id: str
  dest_phrase: str
  relation: str  # 'next to' or 'in'
  template_idx: int


def make_command(
    target_id: str,
    dest_id: str,
    relation: str = 'next to',
    rng: np.random.Generator | None = None,
    use_disambiguating_phrase: bool = False,
) -> CommandSpec:
  """Builds a natural spoken command string and structured ground-truth label."""
  if rng is None:
    rng = np.random.default_rng(0)
  template_idx = int(rng.integers(0, len(COMMAND_TEMPLATES)))
  target_phrase = OBJECT_PHRASES.get(target_id, (target_id.replace('_', ' '), ''))[0]
  if use_disambiguating_phrase and target_id == 'red_mug':
    target_phrase = 'bright red mug'
  dest_phrase = OBJECT_PHRASES.get(dest_id, (dest_id.replace('_', ' '), ''))[0]
  text = COMMAND_TEMPLATES[template_idx].format(
      target=target_phrase, rel=relation, dest=dest_phrase
  )
  return CommandSpec(
      text=text,
      target_id=target_id,
      target_phrase=target_phrase,
      dest_id=dest_id,
      dest_phrase=dest_phrase,
      relation=relation,
      template_idx=template_idx,
  )


def inject_asr_noise(
    command: str, word_sub_prob: float = 0.0, seed: int = 0
) -> str:
  """Simulates Whisper transcription errors for ablation studies."""
  if word_sub_prob <= 0.0:
    return command
  rng = np.random.default_rng(seed)
  out: list[str] = []
  for tok in command.split():
    clean = tok.lower().strip('.,?!')
    if clean in PHONETIC_SWAPS and rng.random() < word_sub_prob:
      choices = PHONETIC_SWAPS[clean]
      out.append(str(choices[int(rng.integers(0, len(choices)))]))
    else:
      out.append(tok)
  return ' '.join(out)


@dataclasses.dataclass(frozen=True)
class ParsedCommand:
  """Lightweight grounding result from a free-form spoken command string."""

  text: str
  target_body: str | None
  target_phrase: str
  dest_id: str | None
  relation: str  # 'in' or 'next to'
  confidence: float
  ambiguous: bool
  note: str


# Exact visual colors and object nouns for every kitchen & tabletop item
OBJECT_ATTRIBUTES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    'red_mug': (frozenset({'red', 'bright red'}), frozenset({'mug', 'cup'})),
    'dark_red_mug': (frozenset({'dark red', 'maroon', 'burgundy', 'red', 'dark'}), frozenset({'mug', 'cup'})),
    'blue_mug': (frozenset({'blue'}), frozenset({'mug', 'cup'})),
    'green_mug': (frozenset({'green'}), frozenset({'mug', 'cup'})),
    'red_can': (frozenset({'red'}), frozenset({'can', 'soup'})),
    'yellow_can': (frozenset({'yellow'}), frozenset({'can'})),
    'teal_box': (frozenset({'teal', 'cyan'}), frozenset({'box', 'carton'})),
    'orange_box': (frozenset({'orange'}), frozenset({'box', 'carton'})),
    'amber_jar': (frozenset({'amber', 'brown'}), frozenset({'jar', 'bottle'})),
    'green_jar': (frozenset({'green'}), frozenset({'jar', 'bottle'})),
    'milk_carton': (frozenset({'white', 'blue'}), frozenset({'milk', 'carton', 'box'})),
    'espresso_cup': (frozenset({'white', 'cream', 'beige'}), frozenset({'espresso', 'cup', 'mug'})),
    'cooking_pot': (frozenset({'blue'}), frozenset({'pot', 'pan', 'cooking', 'saucepan'})),
    'pepper_shaker': (frozenset({'black', 'brown', 'dark', 'gray', 'grey'}), frozenset({'pepper', 'shaker', 'mill'})),
    'electric_kettle': (frozenset({'silver', 'gray', 'grey', 'steel', 'metal'}), frozenset({'kettle', 'electric'})),
    'dish_soap': (frozenset({'teal', 'green', 'cyan'}), frozenset({'soap', 'dish', 'bottle', 'dispenser'})),
    'yellow_sponge': (frozenset({'yellow', 'green'}), frozenset({'sponge', 'scrubber'})),
    'spice_jar_red': (frozenset({'red'}), frozenset({'spice', 'jar'})),
    'spice_jar_green': (frozenset({'green'}), frozenset({'spice', 'jar'})),
    'spice_jar_gold': (frozenset({'gold', 'yellow'}), frozenset({'spice', 'jar'})),
}

_MULTI_COLOR_WORDS = ('dark red', 'bright red', 'light blue', 'dark blue', 'blue green')
_SINGLE_COLOR_WORDS = (
    'red', 'blue', 'green', 'yellow', 'teal', 'orange', 'amber', 'gold',
    'white', 'black', 'purple', 'pink', 'brown', 'gray', 'grey', 'silver',
    'cyan', 'maroon', 'burgundy', 'cream', 'beige', 'steel', 'metal',
    'magenta', 'violet', 'navy', 'tan', 'crimson', 'coral', 'dark', 'bright',
)
_FILLER_WORDS = frozenset({
    'put', 'pick', 'up', 'grab', 'move', 'bring', 'get', 'fetch', 'place',
    'set', 'take', 'carry', 'hand', 'give', 'the', 'a', 'an', 'please',
    'can', 'you', 'could', 'would', 'me', 'it', 'that', 'this', 'my',
    'and', 'item', 'object', 'thing', 'piece', 'from', 'off', 'counter',
    'table', 'island', 'kitchen', 'shelf', 'now',
})


def _extract_obj_constraints(obj_part: str) -> tuple[list[str], list[str]]:
  """Extracts requested (colors, nouns/content words) strictly from obj_part."""
  working = f' {obj_part} '
  colors: list[str] = []
  for mc in _MULTI_COLOR_WORDS:
    if f' {mc} ' in working:
      colors.append(mc)
      working = working.replace(f' {mc} ', ' ')
  nouns: list[str] = []
  for tok in working.split():
    if tok in _FILLER_WORDS:
      continue
    # Treat 'orange' as a color only when another object noun exists
    if tok in _SINGLE_COLOR_WORDS:
      colors.append(tok)
    else:
      nouns.append(tok)
  # If user said e.g. "grab the orange" (no noun), treat orange as a noun query
  if not nouns and 'orange' in colors and len(colors) == 1:
    colors = []
    nouns = ['orange']
  return colors, nouns


def _matches_color(req_color: str, oid: str, item_colors: frozenset[str]) -> bool:
  if req_color == 'bright red':
    return oid == 'red_mug' or (req_color in item_colors)
  if req_color == 'dark red':
    return oid == 'dark_red_mug' or (req_color in item_colors)
  if req_color == 'bright':
    return oid != 'dark_red_mug' and 'dark' not in item_colors
  if req_color == 'dark':
    return 'dark' in item_colors or 'dark red' in item_colors
  return req_color in item_colors


def parse_spoken_command(
    text: str,
    available_bodies: list[str] | tuple[str, ...],
    default_dest_id: str = 'white_bowl',
) -> ParsedCommand:
  """Strictly parses a free-form command, rejecting wrong colors & unknown items."""
  lower = ' '.join(text.lower().replace('?', '').replace('.', '').replace(',', '').split())
  if not lower:
    return ParsedCommand(
        text=text, target_body=None, target_phrase='', dest_id=default_dest_id,
        relation='next to', confidence=0.0, ambiguous=False, note='Empty command'
    )

  # Detect placement relation — only stack vertically if explicitly requested!
  if any(tok in lower for tok in (' on top of ', ' stack ', ' atop ', ' stacked on ')):
    relation = 'on_top'
  elif any(tok in lower for tok in (' in the ', ' into ', ' inside ')):
    relation = 'in'
  else:
    relation = 'next to'

  # Split around relation/destination words so destination noun doesn't confuse target
  split_marker = None
  for marker in (
      ' on top of the ', ' on top of ', ' stacked on the ', ' stacked on ',
      ' atop the ', ' atop ', ' onto the ', ' onto ',
      ' into the ', ' inside the ', ' in the ',
      ' next to the ', ' beside the ', ' near the ', ' on the ', ' to the ',
  ):
    if marker in lower:
      split_marker = marker
      break
  if split_marker:
    obj_part, dest_part = lower.split(split_marker, 1)
  else:
    obj_part, dest_part = lower, ''

  # Match destination (supports island bowl/plate AND whole-kitchen zones!)
  dest_id = default_dest_id
  if 'stove' in dest_part or 'burner' in dest_part:
    dest_id = 'stove'
  elif 'sink' in dest_part:
    dest_id = 'sink_counter'
  elif 'espresso' in dest_part or 'coffee' in dest_part:
    dest_id = 'espresso_counter'
  elif 'fridge' in dest_part or 'refrigerator' in dest_part:
    dest_id = 'fridge_counter'
  elif 'island' in dest_part and 'bowl' not in dest_part:
    dest_id = 'island_bowl'
  elif 'wooden' in dest_part and 'bowl' in dest_part:
    dest_id = 'wooden_bowl'
  elif 'white' in dest_part and 'bowl' in dest_part:
    dest_id = 'white_bowl'
  elif 'plate' in dest_part:
    dest_id = 'ceramic_plate'

  req_colors, req_nouns = _extract_obj_constraints(obj_part)
  if not req_colors and not req_nouns:
    return ParsedCommand(
        text=text, target_body=None, target_phrase='', dest_id=dest_id,
        relation=relation, confidence=0.10, ambiguous=False,
        note='No object named in command — please clarify',
    )

  # Strict filtering: EVERY requested color AND EVERY requested noun must match!
  matches: list[tuple[float, str, str]] = []
  noun_only_matches: list[str] = []
  for bname in available_bodies:
    oid = bname.split('_', 2)[2] if bname.startswith('dist_') else bname
    phrase = OBJECT_PHRASES.get(oid, (oid.replace('_', ' '), ''))[0]
    item_colors, item_nouns = OBJECT_ATTRIBUTES.get(
        oid, (frozenset(), frozenset(oid.split('_')))
    )
    nouns_ok = all(n in item_nouns for n in req_nouns)
    if nouns_ok and req_nouns:
      noun_only_matches.append(phrase)
    if not nouns_ok:
      continue
    colors_ok = all(_matches_color(c, oid, item_colors) for c in req_colors)
    if not colors_ok:
      continue
    # Exact specificity bonus: 'red mug' should prefer bright red_mug over dark_red_mug
    score = 2.0 + len(req_colors) * 1.5 + len(req_nouns) * 1.5
    if phrase in obj_part:
      score += 1.0
    if req_colors == ['red'] and oid == 'dark_red_mug':
      score -= 0.8
    matches.append((score, bname, phrase))

  query_desc = ' '.join([*req_colors, *req_nouns])
  if not matches:
    hint = ''
    if noun_only_matches:
      uniq = list(dict.fromkeys(noun_only_matches))
      hint = f' (available: {", ".join(uniq)})'
    return ParsedCommand(
        text=text, target_body=None, target_phrase='', dest_id=dest_id,
        relation=relation, confidence=0.12, ambiguous=False,
        note=f'No "{query_desc}" found in the kitchen{hint}',
    )

  matches.sort(key=lambda x: x[0], reverse=True)
  best_score, best_body, best_phrase = matches[0]
  if len(matches) >= 2 and abs(best_score - matches[1][0]) < 0.5:
    alt_names = ', '.join(m[2] for m in matches[:4] if abs(best_score - m[0]) < 0.5)
    return ParsedCommand(
        text=text, target_body=best_body, target_phrase=best_phrase, dest_id=dest_id,
        relation=relation, confidence=0.42, ambiguous=True,
        note=f'Ambiguous "{query_desc}" — matches: {alt_names}',
    )

  conf = min(0.96, 0.72 + 0.06 * len(req_colors) + 0.06 * len(req_nouns))
  return ParsedCommand(
      text=text, target_body=best_body, target_phrase=best_phrase, dest_id=dest_id,
      relation=relation, confidence=conf, ambiguous=False,
      note=f'Grounded "{best_phrase}" ({best_body}) -> {relation} {dest_id.replace("_", " ")}',
  )
