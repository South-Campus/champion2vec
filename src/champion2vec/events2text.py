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

CS_LANE_MAX = 250
CS_LANE_BIN_SIZE = 10

CS_JUNGLE_MAX = 250
CS_JUNGLE_BIN_SIZE = 10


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


def gold_to_bin(gold):
    # Find the correct bin for the gold value
    for i in range(len(GOLD_BINS) - 1):
        if GOLD_BINS[i] <= gold < GOLD_BINS[i + 1]:
            return GOLD_BIN_LABELS[i]
    return GOLD_BIN_LABELS[-1]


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
    else:
        raise ValueError(f"Unsupported grammar version: {grammar_version}")

    # takes timestamp sorted dataframe for a single game as input
    if readable:
        header = f"GAMESTART PID_{participant_id} championID_{champion_id_to_name(game_df.iloc[0]['championId_' + str(participant_id)])} gameID {game_df.iloc[0]['matchId']}\n"
    else:
        header = f"GAMESTART PID_{participant_id} championID_{game_df.iloc[0]['championId_' + str(participant_id)]} gameID {game_df.iloc[0]['matchId']}\n"
    text = ""
    currentTime = None
    currentMinute = -1

    inventory = []
    inventory_history = []
    last_inventoy_action_time = -1

    level = 1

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

            text += f"MIN_{currentMinute}\n"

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

        # EVENTS
        if row["participantId"] == participant_id:
            # event line
            if not (log_item_destroyed) and eventType == "ITEM_DESTROYED":
                continue

            line = f"EVENT {eventType} "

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
                line += eventPosition

            # Kills and Assists
            elif eventType == "CHAMPION_KILL" or eventType == "CHAMPION_ASSIST":
                line += f"PID_{row['victimId']} "
                line += eventPosition

            # Remaining; Building Related Events
            else:
                line += eventPosition

            text += line + "\n"

        # Death event
        if eventType == "CHAMPION_KILL" and row["victimId"] == participant_id:
            text += "EVENT DEATH "
            text += eventPosition
            text += "\n"

    return (header, text)


from champion2vec.utils import item_ids, champion_ids


def build_vocab(items=item_ids, champions=champion_ids):
    SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[MASK]", "[CLS]", "[SEP]"]

    tokens = set(SPECIAL_TOKENS)

    # Core grammar tokens
    tokens.update(["GAMESTART", "STATE", "EVENT", "INVENTORY", "DEATH"])

    # Minutes
    max_minutes = 60
    for m in range(max_minutes + 1):
        tokens.add(f"MIN_{m}")

    # Levels
    for lvl in range(1, 19):
        tokens.add(f"LEVEL_{lvl}")
        tokens.add(f"TO_{lvl}")

    # Participants
    for pid in range(1, 11):
        tokens.add(f"PID_{pid}")

    # Gold bins
    for label in GOLD_BIN_LABELS:
        tokens.add(f"GOLD_{label}")

    # Lane CS bins
    tokens.add("CS_LANE_0")
    tokens.add("CS_LANE_250_PLUS")
    tokens.add("CS_LANE_UNKNOWN")

    for lower in range(1, CS_LANE_MAX + 1, CS_LANE_BIN_SIZE):
        upper = lower + CS_LANE_BIN_SIZE - 1
        tokens.add(f"CS_LANE_{lower}_{upper}")

    # Jungle CS bins
    tokens.add("CS_JUNGLE_0")
    tokens.add("CS_JUNGLE_250_PLUS")
    tokens.add("CS_JUNGLE_UNKNOWN")

    for lower in range(1, CS_JUNGLE_MAX + 1, CS_JUNGLE_BIN_SIZE):
        upper = lower + CS_JUNGLE_BIN_SIZE - 1
        tokens.add(f"CS_JUNGLE_{lower}_{upper}")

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

    # Map Regions
    tokens.update(ALL_REGION_TOKENS)

    # Items
    if items is not None:
        tokens.update({f"ITEM_{i}" for i in items})

    # Champions
    if champions is not None:
        tokens.update({f"championID_{c}" for c in champions})

    # Event types
    tokens.update(EVENT_TYPES)

    # Convert to deterministic ordering
    tokens = sorted(tokens)

    vocab = {tok: idx for idx, tok in enumerate(tokens)}

    return vocab
