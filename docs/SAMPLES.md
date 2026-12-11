# Sample translations (small, seed 2, beam 5, Flickr 2016 test)

Random sentences (fixed RNG seed 0, not cherry-picked) and the lowest sentence-BLEU failures (reference at least 6 words).

## Random sample

| German source | Reference | Model output | sent-BLEU |
|---|---|---|---|
| Das ist ein Clown in einer Grundschule. | This is a clown at an elementary school. | This is a clown in a fuzzy statue. | 31.6 |
| Eine Frau liegt auf einem Sofa und lacht. | A woman is laying down on a sofa laughing. | A woman is laying on a couch laughing. | 36.1 |
| Ein Mann mittleren Alters mit roten Haaren und Brille hält einen Säugling. | A middle-aged man with red-hair and glasses holding an infant. | A middle-aged man with red hair and glasses is holding an infant. | 42.5 |
| Ein sehr kleiner Junge guckt nach vorne während er in einen kleinen Gegenstand beißt. | A very young boy stares ahead as he is biting onto a small object. | A very young boy looking forward while biting a small object. | 34.0 |
| Die zwei Kinder Spielen auf dem Spielplatz. | The two kids are playing at the playground. | The two children are playing on the playground. | 26.1 |
| Ein Mann in Uniform und ein Mann in einem blauen Hemd stehen vor einem Wagen. | A man in uniform and a man in a blue shirt are standing in front of a truck. | A man in a uniform and a man in a blue shirt are standing in front of a cart. | 75.9 |

## Failure cases (lowest sentence BLEU)

| German source | Reference | Model output | sent-BLEU |
|---|---|---|---|
| Der Dalai Lama bei einem Empfang, zu dem Besucher Nelken, Schirme und Gebetsfahnen bringen. | The Dali Lama during a reception where participants have brought carnations, parasols and prayer flags. | There is an Obama llama with visible visible while holding an umbrella, strapped up. | 2.7 |
| Ein Crack-Opfer tut so, als würde es seine Hände aufwärmen wollen, raucht aber in Wahrheit Crack. | A crackhead is pretending to keep his hands warm but actually he is smoking crack. | A hrial hiker presenting pottery as he looks warmly as he looks warmly in Canadian dress. | 3.0 |
| Die # 8 von Iowa State streckt den Arm in Richtung eines Spielers der Texas AM beim Versuch, ihn zu tackeln. | # 8 for Iowa State stiff arms a Texas AM player attempting to tackle him. | The 80's Sow is stretching his arm towards a play in the Texas A&amp;M. | 3.0 |
| Zwei Schauspieler inszenieren einen Kampf vor einen gebannten Publikum. | Two performers putting on a mock fight for an audience that is watching attentively. | Two actors are performing a match in front of a sparse crowd. | 3.5 |
| Beim Besuch von Maya-Ruinen zeigt ein Führer in Richtung weiterer Sehenswürdigkeiten. | While visiting the Mayan ruins, a guide points in the direction of more attractions. | A May visiting a Ma ruins points to each other. | 3.6 |
| Ein britischer Gentleman in voller militärischer Uniform winkt mit seiner Mütze Leuten zu, die im Hintergrund sitzen und auf den Kanal blicken. | A British gentleman, dressed in full military uniform, waving his hat with a background of people sitting back and looking out onto the waterway. | A sparkler in military uniform waves to people sitting in the background. | 3.6 |
