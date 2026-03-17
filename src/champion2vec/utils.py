import requests
import champion2vec.constants as consts


# Load Champion and Item Data

item_data = requests.get(consts.ITEM_URL).json()["data"]  # dict of items
item_ids = {i for i in item_data.keys()}


def item_id_to_name(item_id):
    item_id = str(item_id)
    if item_id in item_data:
        return item_data[item_id]["name"]
    return "UNKNOWN ITEM"


def item_name_to_id(item_name):
    for id_, item in item_data.items():
        if item["name"].lower() == item_name.lower():
            return int(id_)
    return -1


champion_data = requests.get(consts.CHAMPIONS_URL).json()["data"]  # dict of champions
champion_ids = {c["key"] for c in champion_data.values()}


def champion_name_to_id(champion_name):
    for champ_name, champ_info in champion_data.items():
        if champ_name.lower() == champion_name.lower():
            return int(champ_info["key"])
    return -1


def champion_id_to_name(champion_id):
    for champ_name, champ_info in champion_data.items():
        if int(champ_info["key"]) == champion_id:
            return champ_name
    return "UNKNOWN CHAMPION"


def champion_id_to_tag(champion_id: int) -> list[str]:
    """Return champion tags for a champion ID, or an empty list when missing."""
    try:
        champion_id = int(champion_id)
    except TypeError, ValueError:
        return []

    for champ_info in champion_data.values():
        if int(champ_info["key"]) == champion_id:
            tags = champ_info.get("tags", [])
            return sorted(tags) if isinstance(tags, list) else []
    return []


# Participant ID → Position mapping (1–5 blue team, 6–10 red team; same order on both sides)
_PARTICIPANT_POSITION = {
    1: "Top Lane",
    2: "Jungle",
    3: "Mid Lane",
    4: "ADC",
    5: "Support",
    6: "Top Lane",
    7: "Jungle",
    8: "Mid Lane",
    9: "ADC",
    10: "Support",
}


def participant_id_to_position(participant_id: int) -> str:
    """Return the position name for a participant ID (1–10).

    IDs 1–5 are the blue team and 6–10 are the red team;
    the position order is identical on both sides (Top, Jungle, Mid, ADC, Support).

    Returns "UNKNOWN POSITION" for IDs outside the expected range.
    """
    return _PARTICIPANT_POSITION.get(participant_id, "UNKNOWN POSITION")
