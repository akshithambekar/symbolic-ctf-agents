#LTL Roles Setup

3 sets of roles are needed when in 2v2 and 3v3 environment.
2 sets of roles are needed when 1v1 environment
------------------------------------------------------------
Roles:

Attacker:
Will be the role that takes the flag and moves progression to the other side.



Defender:
Defends the flag at all times and in prevention of flag being taken from other time.


Main Support:
Typically for 3v3 environment setting, third role is going to supporting either based on logical decision 
Main harder role as it will depend it's predicted other side's move.
------------------------------------------------------------
Default Role:

Every agent will have this default role based on following logical ltl list:

1. Basic Movement Operation
2. Restrict's invalid prompt that isn't part of the game
3. Restrinct violation constraint based on MCTF game rules
4. default speed and reach.

------------------------------------------------------------


