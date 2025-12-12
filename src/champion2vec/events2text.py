from champion2vec.utils import champion_id_to_name, item_id_to_name
from champion2vec.map_utils import position_to_region


def player_events_to_text(game_df, participant_id):
    # takes timestamp sorted dataframe for a single game as input
    header = f"GAMESTART PID_{participant_id} championID_{game_df.iloc[0]['championId_'+str(participant_id)]} gameID {game_df.iloc[0]['matchId']}\n"
    text = ""
    currentMinute = -1
    
    inventory = []

    level = 1
    last_item = None
    for _, row in game_df.iterrows():
        eventPosition = position_to_region(row['positionX'], row['positionY'])
        eventType = row['type']

        # STATE
        minute = row['timestamp'] // 60000
        if currentMinute != minute:
            currentMinute = minute
            playerPosition = position_to_region(row['positionX_'+str(participant_id)], row['positionY_'+str(participant_id)])
            creepsLane = row['minionsKilled_'+str(participant_id)]
            creepsJungle = row['jungleMinionsKilled_'+str(participant_id)]
            currentGold = row['currentGold_'+str(participant_id)]
            text += f"MIN_{currentMinute}\n"
            inventory_str = " ".join([f"ITEM_{item}" for item in inventory])
            text += f"STATE LEVEL_{level} {playerPosition} CREEPS_LANE_{creepsLane} CREEPS_JUNGLE_{creepsJungle} GOLD_{currentGold} INVENTORY {inventory_str}\n"

        # EVENTS
        if row['participantId'] == participant_id:
            
            
            # event line
            line = f"EVENT {eventType} "

            # Ward and Level events
            if eventType == 'WARD_PLACED' or eventType == 'WARD_KILL':
                line += f"{row['wardType']} "
            elif eventType == 'LEVEL_UP':
                level = row['level']
                line += f"TO_{level} "

            # Inventory events
            elif eventType == 'ITEM_PURCHASED':
                line += f"ITEM_{row['itemId']} "
                inventory.append(row['itemId'])
                last_item = row['itemId']
            elif eventType == 'ITEM_SOLD':
                line += f"ITEM_{row['itemId']} "
                if row['itemId'] in inventory:
                    inventory.remove(row['itemId'])
            elif eventType == 'ITEM_UNDO':
                line += f"ITEM_{last_item} "
                if last_item in inventory:
                    inventory.remove(last_item)
            elif eventType == 'ITEM_DESTROYED':
                line += f"ITEM_{row['itemId']} "
                if row['itemId'] in inventory:
                    inventory.remove(row['itemId'])

            # Elite Monster events
            elif eventType == 'ELITE_MONSTER_KILL' or eventType == 'ELITE_MONSTER_ASSIST':
                line += f"{row['monsterType']} "
                line += eventPosition

            # Kills and Assists
            elif eventType == 'CHAMPION_KILL' or eventType == 'CHAMPION_ASSIST':
                line += f"PID_{row['victimId']} "
                line += eventPosition
            else:
                line += eventPosition
                
            text += line + "\n"

        if eventType == 'CHAMPION_KILL' and row['victimId'] == participant_id:
            text += "EVENT DEATH "
            text += eventPosition
            text += "\n"

    return (header, text)





def player_events_to_text_readable(game_df, participant_id):
    # takes timestamp sorted dataframe for a single game as input
    header = f"GAMESTART PID_{participant_id} Champion {champion_id_to_name(game_df.iloc[0]['championId_'+str(participant_id)])} gameID {game_df.iloc[0]['matchId']}\n"
    text = ""
    currentMinute = -1
    
    inventory = []

    level = 1
    last_item = None
    for _, row in game_df.iterrows():
        eventPosition = position_to_region(row['positionX'], row['positionY'])
        eventType = row['type']

        # STATE
        minute = row['timestamp'] // 60000
        if currentMinute != minute:
            currentMinute = minute
            playerPosition = position_to_region(row['positionX_'+str(participant_id)], row['positionY_'+str(participant_id)])
            creepsLane = row['minionsKilled_'+str(participant_id)]
            creepsJungle = row['jungleMinionsKilled_'+str(participant_id)]
            currentGold = row['currentGold_'+str(participant_id)]
            text += f"MIN_{currentMinute}\n"
            inventory_str = " ".join([f"{item_id_to_name(item)}" for item in inventory])
            text += f"STATE LEVEL_{level} {playerPosition} CREEPS_LANE_{creepsLane} CREEPS_JUNGLE_{creepsJungle} GOLD_{currentGold} INVENTORY {inventory_str}\n"

        # EVENTS
        if row['participantId'] == participant_id:
            
            
            # event line
            line = f"EVENT {eventType} "

            # Ward and Level events
            if eventType == 'WARD_PLACED' or eventType == 'WARD_KILL':
                line += f"{row['wardType']} "
            elif eventType == 'LEVEL_UP':
                level = row['level']
                line += f"TO_{level} "

            # Inventory events
            elif eventType == 'ITEM_PURCHASED':
                line += item_id_to_name(row['itemId']) + " "
                inventory.append(row['itemId'])
                last_item = row['itemId']
            elif eventType == 'ITEM_SOLD':
                line += item_id_to_name(row['itemId']) + " "
                if row['itemId'] in inventory:
                    inventory.remove(row['itemId'])
            elif eventType == 'ITEM_UNDO':
                line += item_id_to_name(last_item) + " "
                if last_item in inventory:
                    inventory.remove(last_item)
            elif eventType == 'ITEM_DESTROYED':
                line += item_id_to_name(row['itemId']) + " "
                if row['itemId'] in inventory:
                    inventory.remove(row['itemId'])
            
            # Elite Monster events
            elif eventType == 'ELITE_MONSTER_KILL' or eventType == 'ELITE_MONSTER_ASSIST':
                line += f"{row['monsterType']} "
                line += eventPosition

            # Kills and Assists
            elif eventType == 'CHAMPION_KILL' or eventType == 'CHAMPION_ASSIST':
                line += f"PID_{row['victimId']} "
                line += eventPosition
            else:
                line += eventPosition
                
            text += line + "\n"

        if eventType == 'CHAMPION_KILL' and row['victimId'] == participant_id:
            text += "EVENT DEATH "
            text += eventPosition
            text += "\n"

    return (header, text)