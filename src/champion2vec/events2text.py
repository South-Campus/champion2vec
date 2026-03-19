<<<<<<< HEAD
from dataclasses import dataclass
from champion2vec.map_utils import position_to_region, ALL_REGION_TOKENS

# Grammar versions
@dataclass(frozen=True)
class GrammarConfig:
    name: str
    include_state: bool = True
    include_inventory: bool = True
    include_items: bool = True
    include_item_destruction: bool = True
    include_state_diff: bool = False

    def __post_init__(self):
        if self.include_inventory and not self.include_state:
            raise ValueError(
                "include_inventory=True requires include_state=True"
            )

GRAMMAR_V0 = GrammarConfig(
    name="state_inventory",
    include_state=True,
    include_inventory=True,
    include_items=True,
    include_item_destruction=True,
    include_state_diff=False,
)

GRAMMAR_V1 = GrammarConfig(
    name="state_noinventory",
    include_state=True,
    include_inventory=False,
    include_items=False,
    include_item_destruction=False,
    include_state_diff=False,
)

GRAMMAR_V2 = GrammarConfig(
    name="statediff_nostate",
    include_state=False,
    include_inventory=False,
    include_items=False,
    include_item_destruction=False,
    include_state_diff=True,
)

GRAMMAR_V3 = GrammarConfig(
    name="include_all",
    include_state=True,
    include_inventory=True,
    include_items=True,
    include_item_destruction=True,
    include_state_diff=True,
)

GRAMMAR_V4 = GrammarConfig(
    name="statediff_nostate_include_items",
    include_state=False,
    include_inventory=False,
    include_items=True,
    include_item_destruction=False,
    include_state_diff=True,
)

GRAMMAR_REGISTRY = {
    GRAMMAR_V0.name: GRAMMAR_V0,
    GRAMMAR_V1.name: GRAMMAR_V1,
    GRAMMAR_V2.name: GRAMMAR_V2,
    GRAMMAR_V3.name: GRAMMAR_V3,
    GRAMMAR_V4.name: GRAMMAR_V4,
}

def get_grammar_config(name: str) -> GrammarConfig:
    if name not in GRAMMAR_REGISTRY:
        raise ValueError(f"Unknown grammar version: {name}")
    return GRAMMAR_REGISTRY[name]

EVENT_TYPES = (
    'CHAMPION_KILL',
    'CHAMPION_ASSIST',
    'ITEM_PURCHASED',
    'ITEM_UNDO',
    'ITEM_SOLD',
    'ITEM_DESTROYED',
    'LEVEL_UP',
    'SKILL_LEVEL_UP',
    'WARD_PLACED',
    'WARD_KILL',
    'ELITE_MONSTER_KILL',
    'ELITE_MONSTER_ASSIST',
    'TURRET_PLATE_DESTROYED',
    'BUILDING_KILL',
    'BUILDING_ASSIST'
)

# ---------------------------------------------#
# Binning gold and CS into discrete categories #
# ---------------------------------------------#
=======
from champion2vec.utils import champion_id_to_name, item_id_to_name
from champion2vec.map_utils import position_to_region, ALL_REGION_TOKENS

# Grammar versions
GRAMMAR_VERSION_V0 = "full_state_inventory"
GRAMMAR_VERSION_V1 = "full_state_no_inventory"

EVENT_TYPES = (
    "CHAMPION_KILL",
    "CHAMPION_ASSIST",
    "ITEM_PURCHASED",
    "ITEM_UNDO",
    "ITEM_SOLD",
    "ITEM_DESTROYED",
    "LEVEL_UP",
    "WARD_PLACED",
    "WARD_KILL",
    "ELITE_MONSTER_KILL",
    "ELITE_MONSTER_ASSIST",
    "TURRET_PLATE_DESTROYED",
    "BUILDING_KILL",
    "BUILDING_ASSIST",
)

GOLD_BINS = [0, 50, 75, 150, 300, 600, 1000, 2000, 2500, 3500, float("inf")]
GOLD_BIN_LABELS = [
    "G_0_49",
    "G_50_74",
    "G_75_149",
    "G_150_299",
    "G_300_599",
    "G_600_999",
    "G_1000_1999",
    "G_2000_2499",
    "G_2500_3499",
    "G_3500_PLUS",
]
>>>>>>> origin/main

def bin_value(value, bins, prefix, zero_token=None):
    if value is None:
        return f"{prefix}_UNKNOWN"

    if zero_token is not None and value == 0:
        return zero_token

<<<<<<< HEAD
    for i in range(len(bins) - 1):
        lower = bins[i]
        upper = bins[i + 1]

        if lower <= value < upper:
            if lower == float("-inf"):
                return f"{prefix}_LT_{int(upper)}"      # LT = Less Than
            elif upper == float("inf"):
                return f"{prefix}_{int(lower)}_PLUS"
            else:
                return f"{prefix}_{int(lower)}_{int(upper)-1}"

    return f"{prefix}_UNKNOWN"



# STATE BINS
GOLD_BINS = [0, 50, 75, 150, 300, 600, 1000, 2000, 2500, 3500, float("inf")]
CS_BINS = [0] + list(range(1, 250 + 10, 10)) + [float("inf")]
=======

def bin_lane_cs(cs: int) -> str:
    if cs is None:
        return "CS_LANE_UNKNOWN"
    if cs == 0:
        return "CS_LANE_0"
    if cs >= CS_LANE_MAX + 1:
        return "CS_LANE_250_PLUS"
    lower = ((cs - 1) // CS_LANE_BIN_SIZE) * CS_LANE_BIN_SIZE + 1
    upper = lower + CS_LANE_BIN_SIZE - 1
    return f"CS_LANE_{lower}_{upper}"


def bin_jungle_cs(cs: int) -> str:
    if cs is None:
        return "CS_JUNGLE_UNKNOWN"
    if cs == 0:
        return "CS_JUNGLE_0"
    if cs >= CS_JUNGLE_MAX + 1:
        return "CS_JUNGLE_250_PLUS"
    lower = ((cs - 1) // CS_JUNGLE_BIN_SIZE) * CS_JUNGLE_BIN_SIZE + 1
    upper = lower + CS_JUNGLE_BIN_SIZE - 1
    return f"CS_JUNGLE_{lower}_{upper}"
>>>>>>> origin/main


def gold_to_bin(gold):
    return bin_value(gold, GOLD_BINS, "GOLD")
def cs_lane_to_bin(cs):
    return bin_value(cs, CS_BINS, "CS_LANE", zero_token="CS_LANE_0")
def cs_jungle_to_bin(cs):
    return bin_value(cs, CS_BINS, "CS_JUNGLE", zero_token="CS_JUNGLE_0")

<<<<<<< HEAD
# DIFF BINS
GOLD_DIFF_BINS = [float("-inf"),-1100, -750, -550, -450, -300, -150, 0, 200, 300, 400, 500, 700, float("inf")]
CS_LANE_DIFF_BINS = [0, 3, 6, 9, 12, float("inf")]
CS_JUNGLE_DIFF_BINS = [0, 4, 8, float("inf")]

def cs_lane_diff_to_bin(diff):
    return bin_value(diff, CS_LANE_DIFF_BINS, "CSL_DIFF", zero_token="CSL_DIFF_0")
def cs_jungle_diff_to_bin(diff):
    return bin_value(diff, CS_JUNGLE_DIFF_BINS, "CSJ_DIFF", zero_token="CSJ_DIFF_0")
def gold_diff_to_bin(diff):
    return bin_value(diff, GOLD_DIFF_BINS, "GOLD_DIFF", zero_token="GOLD_DIFF_0")

# PID to Role mapping

PID_TO_ROLE = {
    1: "TOP",
    2: "JUNGLE",
    3: "MID",
    4: "BOT",
    5: "SUPPORT",
}

def map_pid_to_token(target_pid, perspective_pid):
    # determine ally team
    if perspective_pid <= 5:
        ally_team = set(range(1, 6))
=======

def player_events_to_text(
    game_df, participant_id, readable=False, grammar_version=GRAMMAR_VERSION_V0
):
    if grammar_version == GRAMMAR_VERSION_V0:
        log_inventory = True
        log_items = True
        log_item_destroyed = True
    elif grammar_version == GRAMMAR_VERSION_V1:
        log_inventory = False
        log_items = False
        log_item_destroyed = False
>>>>>>> origin/main
    else:
        ally_team = set(range(6, 11))

<<<<<<< HEAD
    # determine role (normalize to 1–5)
    role_idx = ((target_pid - 1) % 5) + 1
    role = PID_TO_ROLE[role_idx]

    # determine ally/enemy
    if target_pid in ally_team:
        return f"ALLY_{role}"
    else:
        return f"ENEMY_{role}"

# ---------------------------------------------#
# Player Events to Text -----------------------#
# ---------------------------------------------#

def player_events_to_text(game_df, participant_id, grammar_config=GRAMMAR_V0):
    if grammar_config is None:
        raise ValueError("grammar_config must be provided")

    include_state = grammar_config.include_state
    include_state_diff = grammar_config.include_state_diff
    include_inventory = grammar_config.include_inventory
    include_items = grammar_config.include_items
    include_item_destroyed = grammar_config.include_item_destruction

    # Takes timestamp sorted dataframe for a single game as input
    header = f"GAMESTART PID_{participant_id} championID_{game_df.iloc[0]['championId_'+str(participant_id)]} gameID {game_df.iloc[0]['matchId']}\n"
    text = ""
    currentTime = None
    currentMinute = -1
    
    if include_state_diff:
        # Initialize previous values for diff calculation
        prev_creepsLane = game_df.iloc[0]['minionsKilled_'+str(participant_id)]             # 0
        prev_creepsJungle = game_df.iloc[0]['jungleMinionsKilled_'+str(participant_id)]     # 0
        prev_gold = game_df.iloc[0]['currentGold_'+str(participant_id)]                     # 500 (starting gold)
=======
    # takes timestamp sorted dataframe for a single game as input
    if readable:
        header = f"GAMESTART PID_{participant_id} championID_{champion_id_to_name(game_df.iloc[0]['championId_' + str(participant_id)])} gameID {game_df.iloc[0]['matchId']}\n"
    else:
        header = f"GAMESTART PID_{participant_id} championID_{game_df.iloc[0]['championId_' + str(participant_id)]} gameID {game_df.iloc[0]['matchId']}\n"
    text = ""
    currentTime = None
    currentMinute = -1
>>>>>>> origin/main

    inventory = []
    inventory_history = []
    last_inventoy_action_time = -1

    level = 1
<<<<<<< HEAD
    
    # Iterate through event rows
    for i, row in game_df.iterrows():
        eventPosition = position_to_region(row['positionX'], row['positionY'])
        eventType = row['type']
        currentTime = row['timestamp']

        # STATE or STATE_DIFF line
        if include_state or include_state_diff:
            minute = currentTime // 60000
            if currentMinute != minute:
                currentMinute = minute
=======

    for _, row in game_df.iterrows():
        eventPosition = position_to_region(row["positionX"], row["positionY"])
        eventType = row["type"]
        currentTime = row["timestamp"]

        # STATE
        minute = currentTime // 60000
        if currentMinute != minute:
            currentMinute = minute
            playerPosition = position_to_region(
                row["positionX_" + str(participant_id)],
                row["positionY_" + str(participant_id)],
            )
            creepsLane = row["minionsKilled_" + str(participant_id)]
            creepsJungle = row["jungleMinionsKilled_" + str(participant_id)]
            currentGold = row["currentGold_" + str(participant_id)]
            gold_bin = gold_to_bin(currentGold)
            cs_lane_bin = bin_lane_cs(creepsLane)
            cs_jungle_bin = bin_jungle_cs(creepsJungle)  # <--- add this line
>>>>>>> origin/main

                # Get current values for gold and CS
                creepsLane = row['minionsKilled_'+str(participant_id)]
                creepsJungle = row['jungleMinionsKilled_'+str(participant_id)]
                currentGold = row['currentGold_'+str(participant_id)]

<<<<<<< HEAD
                if include_state_diff and i != 0:  # Skip diff for the start of the game
                    gold_diff = currentGold - prev_gold
                    cs_lane_diff = creepsLane - prev_creepsLane
                    cs_jungle_diff = creepsJungle - prev_creepsJungle

                    gold_diff_bin = gold_diff_to_bin(gold_diff)
                    cs_lane_diff_bin = cs_lane_diff_to_bin(cs_lane_diff)
                    cs_jungle_diff_bin = cs_jungle_diff_to_bin(cs_jungle_diff)

                    text += f"STATE_DIFF {gold_diff_bin} {cs_lane_diff_bin} {cs_jungle_diff_bin}\n"

                    # Update previous values
                    prev_gold = currentGold
                    prev_creepsLane = creepsLane
                    prev_creepsJungle = creepsJungle

                text += f"MIN_{currentMinute}\n"

                if include_state:
                    gold_bin = gold_to_bin(currentGold)
                    cs_lane_bin = cs_lane_to_bin(creepsLane)
                    cs_jungle_bin = cs_jungle_to_bin(creepsJungle)

                    playerPosition = position_to_region(row['positionX_'+str(participant_id)], row['positionY_'+str(participant_id)])

                    inventory_str = " ".join([f"ITEM_{item}" for item in inventory])
                    text += (
                        f"STATE LEVEL_{level} {playerPosition} "
                        f"{cs_lane_bin} {cs_jungle_bin} "
                        f"{gold_bin} "
                    )
                    if include_inventory:
                        text += f"INVENTORY {inventory_str}"
                    text += "\n"
=======
            if readable:
                inventory_str = " ".join(
                    [f"ITEM_{item_id_to_name(item)}" for item in inventory]
                )
            else:
                inventory_str = " ".join([f"ITEM_{item}" for item in inventory])
            text += (
                f"STATE LEVEL_{level} {playerPosition} "
                f"{cs_lane_bin} {cs_jungle_bin} "
                f"GOLD_{gold_bin} "
            )
            if log_inventory:
                text += f"INVENTORY {inventory_str}"
            text += "\n"
>>>>>>> origin/main

        # EVENTS
        if row["participantId"] == participant_id:
            # event line
<<<<<<< HEAD
            if not(include_item_destroyed) and eventType == 'ITEM_DESTROYED':
=======
            if not (log_item_destroyed) and eventType == "ITEM_DESTROYED":
>>>>>>> origin/main
                continue

            line = f"EVENT {eventType} "

<<<<<<< HEAD
            # Ward events
            if eventType == 'WARD_PLACED' or eventType == 'WARD_KILL':
                line += f"{row['wardType']} "
            
            # Level Events
            elif eventType == 'LEVEL_UP':
                level = row['level']
                line += f"TO_{level} "
            elif eventType == 'SKILL_LEVEL_UP':
                line += f"SKILL_{row['skillSlot']} "
            
            # Inventory events
            elif eventType == 'ITEM_PURCHASED' or eventType == 'ITEM_SOLD' or eventType == 'ITEM_DESTROYED':
                itemId = row['itemId']
                
                if include_items:
                    line += f"ITEM_{itemId} " 
=======
            # Ward and Level events
            if eventType == "WARD_PLACED" or eventType == "WARD_KILL":
                line += f"{row['wardType']} "
            elif eventType == "LEVEL_UP":
                level = row["level"]
                line += f"TO_{level} "

            # Inventory events
            elif (
                eventType == "ITEM_PURCHASED"
                or eventType == "ITEM_SOLD"
                or eventType == "ITEM_DESTROYED"
            ):
                itemId = row["itemId"]

                if log_items:
                    if readable:
                        line += f"ITEM_{item_id_to_name(itemId)} "
                    else:
                        line += f"ITEM_{itemId} "
>>>>>>> origin/main

                if currentTime != last_inventoy_action_time:
                    # save inventory state
                    inventory_history.append(inventory.copy())
                    last_inventoy_action_time = currentTime

                if eventType == "ITEM_PURCHASED":
                    inventory.append(itemId)

                elif eventType == "ITEM_SOLD":
                    if itemId in inventory:
                        inventory.remove(itemId)

                elif eventType == "ITEM_DESTROYED":
                    if itemId in inventory:
                        inventory.remove(itemId)

            elif eventType == "ITEM_UNDO":
                # undo can do multple actions, we are using inventory history for this reason
                if len(inventory_history) > 0:
                    previous = inventory_history.pop()
                    inventory.clear()
                    inventory.extend(previous)

            # Elite Monster events
            elif (
                eventType == "ELITE_MONSTER_KILL" or eventType == "ELITE_MONSTER_ASSIST"
            ):
                line += f"{row['monsterType']} "
                line += f"ASSISTS_{row['numberOfAssists']} "
                line += eventPosition

            # Kills and Assists
<<<<<<< HEAD
            elif eventType == 'CHAMPION_KILL' or eventType == 'CHAMPION_ASSIST':
                line += map_pid_to_token(row['victimId'], participant_id) + " "
                line += f"ASSISTS_{row['numberOfAssists']} "
                line += eventPosition

            # Building events
            elif eventType == 'BUILDING_KILL' or eventType == 'BUILDING_ASSIST':
                line += f"ASSISTS_{row['numberOfAssists']} "
                line += eventPosition
            elif eventType == 'TURRET_PLATE_DESTROYED':
                line += eventPosition

            else:
                print(f"[WARN] Unknown event: {eventType}")
                continue
                
=======
            elif eventType == "CHAMPION_KILL" or eventType == "CHAMPION_ASSIST":
                line += f"PID_{row['victimId']} "
                line += eventPosition

            # Remaining; Building Related Events
            else:
                line += eventPosition

>>>>>>> origin/main
            text += line + "\n"

        # Death event
        if eventType == "CHAMPION_KILL" and row["victimId"] == participant_id:
            text += "EVENT DEATH "
            text += eventPosition
            text += "\n"

    return (header, text)


# ---------------------------------------------#
# Vocabolary ----------------------------------#
# ---------------------------------------------#

def tokens_from_binning(bins, bin_fn, include_zero=False):
    tokens = set()

    for i in range(len(bins) - 1):
        lower = bins[i]
        upper = bins[i + 1]

        if lower == float("-inf"):
            val = upper - 1
        elif upper == float("inf"):
            val = lower
        else:
            val = (lower + upper) / 2

        tokens.add(bin_fn(val))

    if include_zero:
        tokens.add(bin_fn(0))

    return tokens

from champion2vec.utils import item_ids, champion_ids

<<<<<<< HEAD
def build_vocab(grammar_config, items=item_ids ,champions=champion_ids):
=======

def build_vocab(items=item_ids, champions=champion_ids):
>>>>>>> origin/main
    SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[MASK]", "[CLS]", "[SEP]"]
    tokens = set(SPECIAL_TOKENS)

    # Core grammar tokens
<<<<<<< HEAD
    tokens.update(["GAMESTART", "EVENT", "DEATH"])
=======
    tokens.update(["GAMESTART", "STATE", "EVENT", "INVENTORY", "DEATH"])
>>>>>>> origin/main

    if grammar_config.include_state:
        tokens.add("STATE")

    if grammar_config.include_state_diff:
        tokens.add("STATE_DIFF")

    if grammar_config.include_inventory:
        tokens.add("INVENTORY")

    # Time
    for m in range(61):
        tokens.add(f"MIN_{m}")

    # Levels
    if grammar_config.include_state:
        for lvl in range(1, 19):
            tokens.add(f"LEVEL_{lvl}")
    for lvl in range(2, 19):
        tokens.add(f"TO_{lvl}")

    # Participants
    roles = PID_TO_ROLE.values()
    for role in roles:
        #tokens.add(f"ALLY_{role}")     # not used
        tokens.add(f"ENEMY_{role}")

    # Assist Tokens
    for a in range(0, 11):
        tokens.add(f"ASSISTS_{a}")

    # Skill tokens
    for s in range(1, 5):
        tokens.add(f"SKILL_{s}")

    # STATE TOKENS
    if grammar_config.include_state:
        tokens.update(tokens_from_binning(GOLD_BINS, gold_to_bin))
        tokens.update(tokens_from_binning(CS_BINS, cs_lane_to_bin, include_zero=True))
        tokens.update(tokens_from_binning(CS_BINS, cs_jungle_to_bin, include_zero=True))

        tokens.update([
            "CS_LANE_UNKNOWN",
            "CS_JUNGLE_UNKNOWN"
        ])

    # STATE DIFF TOKENS
    if grammar_config.include_state_diff:
        tokens.update(tokens_from_binning(GOLD_DIFF_BINS, gold_diff_to_bin, include_zero=True))
        tokens.update(tokens_from_binning(CS_LANE_DIFF_BINS, cs_lane_diff_to_bin, include_zero=True))
        tokens.update(tokens_from_binning(CS_JUNGLE_DIFF_BINS, cs_jungle_diff_to_bin, include_zero=True))

    # Static tokens (map + wards + monsters)
    tokens.update(ALL_REGION_TOKENS)

<<<<<<< HEAD
    tokens.update([
        "ATAKHAN",
        "BARON_NASHOR",
        "DRAGON",
        "HORDE",
        "RIFTHERALD"
    ])

    tokens.update([
        "BLUE_TRINKET",
        "CONTROL_WARD",
        "SIGHT_WARD",
        "TEEMO_MUSHROOM",
        "YELLOW_TRINKET",
    ])
=======
    # Elite monsters
    tokens.update(["ATAKHAN", "BARON_NASHOR", "DRAGON", "HORDE", "RIFTHERALD"])

    # Wards
    tokens.update(
        [
            "BLUE_TRINKET",
            "CONTROL_WARD",
            "SIGHT_WARD",
            "TEEMO_MUSHROOM",
            "YELLOW_TRINKET",
        ]
    )
>>>>>>> origin/main

    # Items (only if used)
    if grammar_config.include_items and items is not None:
        tokens.update({f"ITEM_{i}" for i in items})

    # Champions
    if champions is not None:
        tokens.update({f"championID_{c}" for c in champions})

    # Event types
    tokens.update(EVENT_TYPES)

    # Finalize
    tokens = sorted(tokens)
    vocab = {tok: idx for idx, tok in enumerate(tokens)}

    return vocab
<<<<<<< HEAD

# For masking in training MLM we want to avoid masking tokens that will not help the model learn better.
def get_non_maskable_tokens(grammar_config):
    tokens = set()

    # Always exclude structural tokens
    tokens.update(["GAMESTART", "EVENT", "DEATH"])

    # Minutes
    tokens.update({f"MIN_{m}" for m in range(61)})

    if grammar_config.include_state:
        tokens.add("STATE")

    if grammar_config.include_state_diff:
        tokens.add("STATE_DIFF")

    if grammar_config.include_inventory:
        tokens.add("INVENTORY")

    return tokens
=======
>>>>>>> origin/main
