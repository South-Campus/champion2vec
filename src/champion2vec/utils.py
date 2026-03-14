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
    for champ_id, champ_name in champion_id_to_name.items():
        if champ_name.lower() == champion_name.lower():
            return champ_id
    return -1

def champion_id_to_name(champion_id):
    for champ_name, champ_info in champion_data.items():
        if int(champ_info["key"]) == champion_id:
            return champ_name
    return "UNKNOWN CHAMPION"



