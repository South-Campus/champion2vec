# Columns

## matchId
Unique identifier for each match. ex. NA1_5257693659
region and number
## timestamp
The timestamp (in milliseconds since epoch) of when the event occurred.
1000 milliseconds = 1 second
## type
event type. ex. CHAMPION_KILL, WARD_PLACED, ITEM_PURCHASED, SKILL_LEVEL_UP

## participantId
The ID of the participant (player) involved in the event. Ranges from 1 to 10 for standard games. 


## killerTeamId
used for elite monster kills which team killed baron or dragon...

## positionX, positionY
The X and Y coordinates on the game map where the event occurred. I think...

## gameVersion
The version of the game when the event took place. ex. 13.11.1.5465.5463
for example patch 15.6 is year 2025

## winningTeam
for the last row of the data for the match, it shows which team won the match.



## summoner1Id_1 to summoner2Id_10
Two summoner spells per player:

summoner1IdX = first summoner spell of player X

summoner2IdX = second summoner spell of player X


## championId_1 to championId_10
these are the champion ids of the players in the match. There are always 10 unique values per match here. 
https://ddragon.leagueoflegends.com/cdn/15.6.1/data/en_US/champion.json
from these api you can map champion id to champion name.