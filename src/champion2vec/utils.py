import requests
import champion2vec.constants as consts


# Load Champion and Item Data

data_items = requests.get(consts.ITEM_URL).json()
item_data = data_items["data"]  # dict of items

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

data_champions = requests.get(consts.CHAMPIONS_URL).json()
champion_data = data_champions["data"]  # dict of champions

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