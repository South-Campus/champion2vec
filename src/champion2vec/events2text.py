from champion2vec.utils import champion_id_to_name, item_id_to_name
from champion2vec.map_utils import position_to_region


def player_events_to_text(game_df, participant_id, readable=False):
    # takes timestamp sorted dataframe for a single game as input
    if readable:
        header = f"GAMESTART PID_{participant_id} championID_{champion_id_to_name(game_df.iloc[0]['championId_'+str(participant_id)])} gameID {game_df.iloc[0]['matchId']}\n"
    else :
        header = f"GAMESTART PID_{participant_id} championID_{game_df.iloc[0]['championId_'+str(participant_id)]} gameID {game_df.iloc[0]['matchId']}\n"
    text = ""
    currentTime = None
    currentMinute = -1
    
    
    inventory = []
    inventory_history = []
    last_inventoy_action_time = -1

    level = 1
    
    for _, row in game_df.iterrows():
        eventPosition = position_to_region(row['positionX'], row['positionY'])
        eventType = row['type']
        currentTime = row['timestamp']

        # STATE
        minute = currentTime // 60000
        if currentMinute != minute:
            currentMinute = minute
            playerPosition = position_to_region(row['positionX_'+str(participant_id)], row['positionY_'+str(participant_id)])
            creepsLane = row['minionsKilled_'+str(participant_id)]
            creepsJungle = row['jungleMinionsKilled_'+str(participant_id)]
            currentGold = row['currentGold_'+str(participant_id)]
            text += f"MIN_{currentMinute}\n"
            if readable:
                inventory_str = " ".join([f"ITEM_{item_id_to_name(item)}" for item in inventory])
            else:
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
            elif eventType == 'ITEM_PURCHASED' or eventType == 'ITEM_SOLD' or eventType == 'ITEM_DESTROYED':
                itemId = row['itemId']
                
                if readable:
                    line += f"ITEM_{item_id_to_name(itemId)} "
                else:
                    line += f"ITEM_{itemId} " 

                if currentTime != last_inventoy_action_time:
                    # save inventory state
                    inventory_history.append(inventory.copy())
                    last_inventoy_action_time = currentTime

                if eventType == 'ITEM_PURCHASED':
                    inventory.append(itemId)

                elif eventType == 'ITEM_SOLD':
                    if itemId in inventory:
                        inventory.remove(itemId)

                elif eventType == 'ITEM_DESTROYED':
                    if itemId in inventory:
                        inventory.remove(itemId)

            elif eventType == 'ITEM_UNDO':
                # undo can do multple actions, we are using inventory history for this reason
                if len(inventory_history) > 0:
                    previous = inventory_history.pop()
                    inventory.clear()
                    inventory.extend(previous)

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

