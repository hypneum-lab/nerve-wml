"""Fixed English stimuli. Order is the tie breaker for tokenizer eligibility."""

import re
from collections import Counter, defaultdict
from functools import cache

TEMPLATES = (
    "Target: {slot}.",
    "Selected entry: {slot}.",
    "Read this entry: {slot}.",
    "Here is the target: {slot}.",
    "Use this entry: {slot}.",
    "Remember this: {slot}.",
    "Identify the following: {slot}.",
    "Consider this: {slot}.",
    "Focus on this: {slot}.",
    "Your prompt reads: {slot}.",
    "The selected text reads: {slot}.",
    "Use the following text: {slot}.",
)

# A colon introduces a citation, so a bare noun needs no inserted article.
# Descriptions supply their own article where appropriate.
_FIELDS = {
    "occupation": (
        (
            "mechanic",
            "listens for knocking under the hood",
            "finds the fault when a car refuses to start",
        ),
        (
            "dentist",
            "pulls rotten teeth under local anesthesia",
            "fills cavities before they grow painful",
        ),
        (
            "pilot",
            "steers an aircraft through turbulence",
            "requests landing clearance on approach",
        ),
        (
            "baker",
            "scores risen dough so steam escapes through neat cuts",
            "pulls hot batches of bagels out before the town wakes",
        ),
        (
            "plumber",
            "clears drains clogged below the sink",
            "replaces leaking pipes behind walls",
        ),
        (
            "nurse",
            "changes bandages and records how wounds heal",
            "checks vital signs between ward rounds",
        ),
        (
            "judge",
            "sentences defendants after the verdict",
            "decides what penalty the law permits after conviction",
        ),
        (
            "lawyer",
            "argues in court on behalf of the accused",
            "represents clients facing criminal charges",
        ),
        (
            "tailor",
            "alters suits to fit individual customers",
            "takes measurements before cutting formal wear",
        ),
        (
            "barber",
            "trims sideburns while clients sit still",
            "shaves chins for paying customers",
        ),
        (
            "soldier",
            "trains to defend a position under enemy fire",
            "follows military orders even in battle",
        ),
        (
            "sailor",
            "secures loose gear before a storm at sea",
            "keeps watch on deck during crossings",
        ),
        (
            "farmer",
            "raises livestock to earn a living",
            "tills rented acres when the ground softens",
        ),
        (
            "miner",
            "descends an ore shaft before the shift begins",
            "extracts coal deep underground",
        ),
        (
            "actor",
            "plays a role in front of audiences",
            "learns fictional dialogue before rehearsals start",
        ),
        (
            "singer",
            "holds high notes through a chorus",
            "uses breath to sustain a melody without accompaniment",
        ),
        (
            "dancer",
            "moves rhythmically across the stage",
            "rehearses leaps in a ballet studio",
        ),
        (
            "author",
            "develops fictional characters over many chapters",
            "writes novels for a living",
        ),
        (
            "poet",
            "composes verse to read aloud",
            "arranges words into stanzas for publication",
        ),
        (
            "editor",
            "corrects copy for a monthly magazine",
            "revises manuscripts before they go to press",
        ),
        (
            "reporter",
            "gathers news for the evening broadcast",
            "interviews witnesses before filing a story",
        ),
        (
            "photographer",
            "adjusts exposure to capture movement in low light",
            "takes portraits of families for pay",
        ),
        (
            "architect",
            "designs houses for difficult sites",
            "draws floor plans to meet zoning rules",
        ),
        (
            "astronaut",
            "trains to work far above the atmosphere",
            "moves between modules while floating in orbit",
        ),
        (
            "banker",
            "reviews loan applications before approving credit",
            "manages deposits on behalf of account holders",
        ),
        (
            "surgeon",
            "removes a burst appendix while the patient sleeps",
            "repairs internal injuries in a sterile operating room",
        ),
        (
            "pharmacist",
            "dispenses prescription drugs across a counter",
            "compounds custom ointments for patients with unusual allergies",
        ),
        (
            "nun",
            "wears a veil after joining a community devoted to prayer",
            "takes religious vows among other women",
        ),
        (
            "teacher",
            "instructs a classroom of children in long division",
            "delivers lessons and grades the assignments",
        ),
        (
            "pope",
            "appoints senior clergy across many nations",
            "serves as spiritual head of Catholics throughout the world",
        ),
        (
            "referee",
            "enforces rules throughout a match",
            "signals fouls to the players",
        ),
        (
            "guard",
            "watches for intruders at a checkpoint",
            "protects an entrance throughout the night",
        ),
        (
            "detective",
            "investigates crimes that remain unsolved",
            "follows clues to establish who took the missing money",
        ),
        (
            "cashier",
            "operates a till until the last shopper leaves",
            "processes payments and hands back receipts",
        ),
        (
            "waiter",
            "takes orders from seated diners",
            "balances loaded trays on the way from the kitchen",
        ),
        (
            "chef",
            "designs menus and tastes each sauce",
            "runs a restaurant kitchen during service",
        ),
        (
            "butcher",
            "cuts meat to sell by weight",
            "divides carcasses into chops for display",
        ),
        (
            "courier",
            "collects signatures when delivering urgent parcels",
            "crosses town with documents that must arrive today",
        ),
        (
            "clown",
            "wears exaggerated makeup to amuse children",
            "stumbles on purpose to make a crowd laugh",
        ),
        (
            "magician",
            "makes borrowed coins disappear on command",
            "distracts an audience while hiding a small object",
        ),
    ),
    "animal": (
        (
            "horse",
            "takes a rider over high hurdles",
            "gallops down the track toward a crowded grandstand",
        ),
        (
            "crab",
            "scuttles sideways across wet sand on jointed legs",
            "tucks its abdomen beneath a broad flattened body",
        ),
        (
            "elephant",
            "reaches overhead to strip whole limbs of their foliage",
            "fans enormous ears to cool its massive body",
        ),
        (
            "monkey",
            "swings through branches while grasping with both hands",
            "peels ripe produce with deft fingers high in the canopy",
        ),
        (
            "seal",
            "rests on coastal ice between dives",
            "senses passing prey underwater with sensitive facial hairs",
        ),
        (
            "lion",
            "hunts in family groups on the grassy plains",
            "grows thick hair around its neck on reaching male adulthood",
        ),
        (
            "tiger",
            "wears stripes over reddish fur from head to tail",
            "stalks prey alone in Asia with dark bands along its flanks",
        ),
        (
            "leopard",
            "keeps its spotted markings even when its fur looks black",
            "hauls heavy kills up into branches",
        ),
        (
            "mole",
            "pushes heaps of earth up through a lawn",
            "digs passages using broad outward facing paws",
        ),
        (
            "wolf",
            "shares wild ancestry with domestic dogs",
            "calls across long distances to keep its pack together",
        ),
        (
            "fox",
            "pounces on rodents with its white tipped tail held high",
            "raids poultry sheds on slender reddish legs",
        ),
        (
            "mouse",
            "squeezes through tiny gaps to nibble stored grain",
            "leaves small dark droppings along indoor walls",
        ),
        (
            "panda",
            "grasps tough green shoots with an enlarged wrist bone serving as a thumb",
            "wears dark eye patches against white fur",
        ),
        (
            "lobster",
            "flicks its muscular tail to dart backward underwater",
            "cracks hard shells with one massive claw",
        ),
        (
            "spider",
            "spins sticky strands across an opening",
            "traps small flying prey and wraps it for later",
        ),
        (
            "camel",
            "kneels to receive loads before crossing dunes",
            "stores fat in raised masses along its spine",
        ),
        (
            "llama",
            "carries packs along high Andean trails",
            "spits when annoyed and yields yarn when shorn",
        ),
        (
            "slug",
            "slides along a moist trail it secretes",
            "nibbles seedlings on damp nights as its shellless body glides past",
        ),
        (
            "goat",
            "browses thorny scrub even on steep ledges",
            "gives rich milk and often grows a pointed beard",
        ),
        (
            "sheep",
            "wears a dense curly covering even as a newborn",
            "gathers in flocks to be shorn each spring",
        ),
        (
            "pig",
            "uses its snout to uncover roots buried in mud",
            "suckles large litters born with curly tails",
        ),
        (
            "cow",
            "chews regurgitated grass while standing in a dairy stall",
            "provides the milk sold by the gallon in grocery stores",
        ),
        (
            "deer",
            "sheds a branching pair of antlers and grows another",
            "browses tender shoots on slender hooved legs",
        ),
        (
            "bee",
            "returns to a colony carrying pollen on its legs",
            "signals the direction of food by moving in loops",
        ),
        (
            "rabbit",
            "digs a network of burrows with many exits",
            "thumps its hind feet when danger approaches",
        ),
        (
            "squirrel",
            "leaps between branches with its fluffy tail stretched behind",
            "buries nuts in scattered hiding places before winter",
        ),
        (
            "shark",
            "draws water through exposed gill slits beside its head",
            "replaces lost teeth from rows behind them",
        ),
        (
            "squid",
            "propels itself backward by expelling a jet of water",
            "seizes prey using a pair of long tentacles",
        ),
        (
            "lizard",
            "basks on sunlit stones to warm its scales",
            "drops part of its tail to escape capture",
        ),
        (
            "whale",
            "sends low songs across entire ocean basins",
            "strains tiny krill through hanging plates",
        ),
        (
            "dolphin",
            "rides bow waves beside fast vessels",
            "uses distinctive calls to recognize companions at sea",
        ),
        (
            "worm",
            "aerates soil as it burrows after rain",
            "moves by contracting segments without using legs",
        ),
        (
            "ant",
            "follows a scent trail left by foraging nestmates",
            "hauls crumbs home to a colony underground",
        ),
        (
            "moth",
            "flutters against lit windows late at night",
            "emerges with powdery wings after transforming inside a cocoon",
        ),
        (
            "flea",
            "jumps between furry hosts despite lacking wings",
            "feeds through skin and leaves itchy bites",
        ),
        (
            "salmon",
            "returns upstream past rapids to lay eggs in freshwater gravel",
            "turns reddish in some populations as spawning approaches",
        ),
        (
            "buffalo",
            "grazes in large herds on African grasslands",
            "defends itself against predators with heavy curved horns",
        ),
        (
            "turtle",
            "withdraws its head behind bony plates when threatened",
            "surfaces for air with a hard shell covering its back",
        ),
        (
            "frog",
            "leaps into ponds on powerful hind legs",
            "lays soft clusters of eggs in shallow pools",
        ),
        (
            "snake",
            "sheds its skin in one long sleeve",
            "flicks a forked tongue to sample passing scents",
        ),
    ),
    "object": (
        (
            "hammer",
            "drives nails with repeated heavy blows",
            "pulls bent fasteners with its curved claw",
        ),
        (
            "bucket",
            "holds several gallons to haul from a well",
            "collects drips under a leak until emptied",
        ),
        (
            "drill",
            "spins a bit to make holes of a chosen width",
            "bores into masonry when pressed forward",
        ),
        (
            "wrench",
            "fits around a bolt head to gain leverage",
            "turns nuts loose by their flat sides",
        ),
        (
            "kettle",
            "heats enough water for several hot drinks",
            "pours from a spout while the lid stays shut",
        ),
        (
            "pencil",
            "leaves erasable marks during a rough sketch",
            "loses length as wood is shaved away to expose the dark core",
        ),
        (
            "needle",
            "passes through cloth with a sharp narrow point",
            "draws thread behind it through several layers",
        ),
        (
            "zipper",
            "joins parallel rows of teeth along the front of a winter parka",
            "opens a long slit with one sliding pull",
        ),
        (
            "mop",
            "soaks up spills across a tiled floor",
            "releases dirty water when its long strands are wrung out",
        ),
        (
            "rake",
            "makes parallel scratches when pulled across soil",
            "gathers fallen leaves with widely spaced teeth",
        ),
        (
            "shovel",
            "digs by taking broad bites of earth",
            "scoops loose gravel out of a trench",
        ),
        (
            "ladder",
            "offers a series of narrow steps up to the roof",
            "rests against a wall to give access above",
        ),
        (
            "anchor",
            "holds a ship in position offshore",
            "bites into the bottom as its chain tightens",
        ),
        (
            "compass",
            "guides hikers by a dial aligned with the poles",
            "points north even far from familiar landmarks",
        ),
        (
            "clock",
            "marks passing hours from the wall",
            "shows minutes elapsed as its hands advance",
        ),
        (
            "mirror",
            "lets drivers inspect traffic without turning around",
            "shows your face when you look into it",
        ),
        (
            "comb",
            "separates tangled hair with evenly spaced teeth",
            "leaves straight tracks when drawn through wet locks",
        ),
        (
            "razor",
            "glides over a lathered chin under light pressure",
            "shaves stubble close against the skin",
        ),
        (
            "towel",
            "absorbs drops from skin after a bath",
            "dries hair when wrapped around a wet head",
        ),
        (
            "pillow",
            "slips inside a washable case with an open end",
            "supports the head through a restless night",
        ),
        (
            "blanket",
            "keeps sleepers warm from neck to toes",
            "lies folded at the foot of a mattress",
        ),
        (
            "curtain",
            "hangs in folds in front of the stage until showtime",
            "slides across a window to block sunlight",
        ),
        (
            "umbrella",
            "opens overhead when rain starts falling",
            "folds its ribs together once the downpour stops",
        ),
        (
            "wallet",
            "keeps identification handy in an inside pocket",
            "holds payment cards behind notes folded flat",
        ),
        (
            "suitcase",
            "accommodates several outfits for a long trip away from home",
            "opens flat so folded shirts can be laid inside",
        ),
        (
            "envelope",
            "carries an address below its gummed edge",
            "hides a letter until the flap is torn",
        ),
        (
            "stamp",
            "pays for postage when stuck in one corner",
            "bears an ink mark showing it has already been used",
        ),
        (
            "candle",
            "melts into wax drips atop a birthday dessert",
            "gives off a steady flame until the fuel runs out",
        ),
        (
            "lantern",
            "shields a portable flame from the wind",
            "lights a campsite long after sunset",
        ),
        (
            "battery",
            "slides between spring contacts to power a portable device",
            "stores charge until a circuit closes",
        ),
        (
            "magnet",
            "pulls loose filings into curved lines",
            "holds notes against a refrigerator without adhesive",
        ),
        (
            "bell",
            "sounds at the end of class each day",
            "swings high above town to mark an important occasion",
        ),
        (
            "whistle",
            "sounds a shrill warning when blown",
            "dangles from a cord beside the pool for emergencies",
        ),
        (
            "balloon",
            "floats above party guests on a long string",
            "swells as air passes through its neck",
        ),
        (
            "spoon",
            "lifts liquid to the lips a little at a time",
            "has a shallow hollow at the end of its handle",
        ),
        (
            "helmet",
            "straps under the chin before a high speed ride",
            "protects the skull in a headfirst fall on pavement",
        ),
        (
            "glove",
            "fits each finger into a separate sleeve",
            "protects the hand while leaving digits free to move",
        ),
        (
            "vase",
            "holds cut stems upright on a windowsill",
            "keeps a bouquet fresh between changes of water",
        ),
        (
            "belt",
            "holds clothing up by tightening around the waist",
            "threads through loops just above the pockets",
        ),
        (
            "button",
            "attaches to cloth with thread through tiny holes",
            "fastens a shirt when pushed through a slit",
        ),
    ),
    "place": (
        (
            "library",
            "lends books for weeks at a time",
            "keeps volumes arranged by subject for readers",
        ),
        (
            "hospital",
            "has wards where the sick recover after operations",
            "admits patients for emergency care",
        ),
        (
            "school",
            "holds lessons for children each weekday",
            "fills with pupils at the start of term",
        ),
        (
            "museum",
            "keeps ancient treasures on public exhibition",
            "displays fragile artifacts behind glass for visitors",
        ),
        (
            "theater",
            "stages live performances before seated audiences",
            "dims the house lights when the play begins",
        ),
        (
            "cinema",
            "sells tickets for movies shown on a giant screen",
            "projects films for paying audiences",
        ),
        (
            "stadium",
            "fills tiered seats around an outdoor pitch",
            "hosts major matches at night under towering floodlights",
        ),
        (
            "airport",
            "handles baggage before travelers board their flights",
            "gives passenger jets a strip of pavement for landing",
        ),
        (
            "station",
            "posts train timetables beside the entrance",
            "has platforms where rail passengers gather",
        ),
        (
            "harbor",
            "provides deep moorings close to coastal trading routes",
            "keeps ships safe from rough open waters",
        ),
        (
            "factory",
            "turns raw materials into finished goods",
            "produces identical parts in long automated runs",
        ),
        (
            "warehouse",
            "fills with stacked pallets awaiting distribution",
            "stores goods until shops need fresh supplies",
        ),
        (
            "zoo",
            "keeps captive wildlife on view for visitors",
            "displays exotic creatures in carefully planned enclosures",
        ),
        (
            "barn",
            "stores hay above a line of wooden stalls",
            "keeps livestock below a loft piled with fodder",
        ),
        (
            "hotel",
            "rents rooms to travelers by the night",
            "offers fresh sheets and a wakeup call to guests",
        ),
        (
            "prison",
            "locks inmates inside cells after evening count",
            "confines convicted criminals throughout their sentences",
        ),
        (
            "castle",
            "overlooks approaches from high towers meant for defense",
            "resists attackers behind thick stone walls with narrow openings",
        ),
        (
            "palace",
            "houses the reigning monarch in splendor among courtiers",
            "contains lavish state apartments reserved for royalty",
        ),
        (
            "temple",
            "receives floral offerings laid before a deity",
            "honors ancient Greek gods behind rows of marble columns",
        ),
        (
            "church",
            "welcomes families bringing a baby for baptism",
            "gathers Christians each Sunday for readings aloud",
        ),
        (
            "mosque",
            "aligns rows of worshippers facing a common direction",
            "fills for congregational prayer at noon on Friday",
        ),
        (
            "monastery",
            "sets aside quiet cells for study and prayer",
            "gathers residents for a common meal eaten in silence",
        ),
        (
            "quarry",
            "supplies blocks of stone from an open pit",
            "yields slabs of marble from stepped terraces",
        ),
        (
            "garage",
            "keeps a parked car out of the rain",
            "opens onto a driveway through a wide door",
        ),
        (
            "embassy",
            "represents a foreign government in the capital",
            "offers consular help to citizens traveling abroad",
        ),
        (
            "forest",
            "shades undergrowth beneath a high leafy canopy",
            "spreads dense branches across miles of upland",
        ),
        (
            "desert",
            "stays dry for months with very little rain",
            "stretches for miles with dunes and sparse scrub",
        ),
        (
            "island",
            "requires a crossing even from the nearest mainland",
            "has water on every side of its coastline",
        ),
        (
            "beach",
            "collects sand where waves reach the coast",
            "fills with sunbathers just above the tide",
        ),
        (
            "cave",
            "extends beyond daylight into hollows lined with dripping stone",
            "opens into natural chambers deep underground",
        ),
        (
            "valley",
            "slopes gently down between two ranges of hills",
            "holds sheltered pastures along a broad river bottom",
        ),
        (
            "canyon",
            "winds between steep cliffs carved by flowing water",
            "drops in sheer steps to a distant river",
        ),
        (
            "mountain",
            "rises far above nearby hills into thinner air",
            "draws climbers toward a summit covered in snow",
        ),
        (
            "volcano",
            "sends hot ash high into the air",
            "erupts when molten material breaks the surface",
        ),
        (
            "glacier",
            "creeps downhill under the weight of accumulated snow",
            "carries boulders in moving ice for many miles",
        ),
        (
            "oasis",
            "lets caravans refill their flasks between dry crossings",
            "supports a cluster of palms around permanent groundwater",
        ),
        (
            "swamp",
            "holds standing water among partly submerged trunks",
            "leaves muddy pools where alligators lie hidden",
        ),
        (
            "tunnel",
            "has portals at either end of a long bore",
            "takes traffic underground through a hillside",
        ),
        (
            "bridge",
            "spans open water to carry traffic across",
            "rests on piers linking opposite shores",
        ),
        (
            "cemetery",
            "sets aside marked plots for the dead",
            "has family names carved into stones along quiet paths",
        ),
    ),
    "food": (
        (
            "bread",
            "rises with yeast before the loaf turns crusty",
            "becomes crisp when slices are heated for breakfast",
        ),
        (
            "rice",
            "soaks up the sauce served with many curries",
            "cooks into separate slender grains in a covered pot",
        ),
        (
            "pasta",
            "includes hollow tubes that hold thick sauces",
            "softens from dry twists when boiled in water",
        ),
        (
            "pizza",
            "comes by the slice with tomato sauce inside a raised rim",
            "carries melted toppings over a flat yeasted base",
        ),
        (
            "soup",
            "simmers with stock before being ladled out",
            "fills deep dishes served steaming as a first course",
        ),
        (
            "salad",
            "takes a little oil and vinegar just before serving",
            "combines crisp leafy greens without heat",
        ),
        (
            "sandwich",
            "holds a filling between slices from the same loaf",
            "travels in a lunchbox with its crusts cut off",
        ),
        (
            "burger",
            "fits a round portion of ground beef into a split bun",
            "holds a grilled patty inside halves sprinkled with sesame",
        ),
        (
            "sausage",
            "holds seasoned mince inside a casing twisted at regular intervals",
            "sizzles in links joined end to end",
        ),
        (
            "steak",
            "sears as a thick slab of beef on the grill",
            "stays pink inside when ordered rare at dinner",
        ),
        (
            "bacon",
            "fries in strips cut from a cured belly",
            "crumbles into crisp smoky bits after it cools",
        ),
        (
            "garlic",
            "divides into small segments beneath a papery covering",
            "releases a sharp aroma when crushed into hot oil",
        ),
        (
            "cheese",
            "ages in wheels that develop a rind",
            "melts in strings when grated over hot dishes",
        ),
        (
            "butter",
            "melts from a yellow pat when a slice is still warm",
            "softens enough to spread when left out of the fridge",
        ),
        (
            "yogurt",
            "fills individual breakfast pots with a tangy cultured mixture",
            "thickens as live bacteria ferment warm milk in a jar",
        ),
        (
            "cream",
            "whips into stiff peaks for dessert toppings",
            "rises on fresh milk and can be skimmed away",
        ),
        (
            "honey",
            "drips slowly from wax cells at harvest",
            "starts as nectar that workers collect on daily trips",
        ),
        (
            "sugar",
            "caramelizes into amber when heated in a pan",
            "sweetens hot drinks as its white granules dissolve",
        ),
        (
            "salt",
            "keeps meat from spoiling when rubbed on in crystals",
            "helps frozen roads thaw when scattered over them",
        ),
        (
            "flour",
            "makes elastic dough when mixed with water and kneaded",
            "fills dusty sacks after fine milling of grain",
        ),
        (
            "ginger",
            "adds a sharp heat when grated into a stir fry",
            "grows underground as a knobbly branching stem",
        ),
        (
            "cereal",
            "goes soggy in cold milk long before lunch",
            "rattles in packets of crisp grain flakes",
        ),
        (
            "popcorn",
            "bursts from kernels into fluffy white pieces",
            "fills tubs at movie counters while still warm",
        ),
        (
            "chocolate",
            "melts from dark bars into a glossy pool",
            "covers dipped berries in a layer that snaps when chilled",
        ),
        (
            "candy",
            "hardens around a small stick as its syrup cools",
            "comes in sour gummy strips that cling to the teeth",
        ),
        (
            "cookie",
            "breaks into crumbs around little pockets of melted chips",
            "browns at the edges as separate scoops spread on a tray",
        ),
        (
            "cake",
            "stands several layers high beneath smooth frosting",
            "feeds wedding guests after the newlyweds cut the first slice",
        ),
        (
            "pie",
            "encloses spiced pumpkin in a shallow crust for Thanksgiving",
            "hides a filling beneath a woven lattice browned on top",
        ),
        (
            "carrot",
            "tapers to a point below its feathery foliage",
            "lends a sweet crunch when its long root is grated raw",
        ),
        (
            "cabbage",
            "grows as a tight head of overlapping leaves",
            "shreds into long ribbons for a crunchy raw side dish",
        ),
        (
            "mushroom",
            "pushes a broad fleshy crown above the damp ground",
            "releases spores from the underside when mature",
        ),
        (
            "broccoli",
            "branches into tight clusters of edible buds",
            "turns bright green after a brief steaming",
        ),
        (
            "pickle",
            "keeps a crisp bite after soaking in spiced vinegar",
            "adds a sour crunch when sliced over deli meats",
        ),
        (
            "jam",
            "spreads easily after crushed summer berries are boiled",
            "keeps in closed jars with a high proportion of sweetener",
        ),
        (
            "mustard",
            "draws its pungency from seeds ground with vinegar",
            "leaves a bright yellow stripe on hot dogs",
        ),
        (
            "peanut",
            "ripens inside a brittle pod beneath the soil",
            "yields an oily spread when roasted and ground",
        ),
        (
            "almond",
            "sits inside a pitted shell beneath a fuzzy hull",
            "yields a teardrop kernel whose brown skin loosens when blanched",
        ),
        (
            "pudding",
            "develops a skin as its vanilla mixture cools in cups",
            "thickens with starch into a smooth milk dessert",
        ),
        (
            "tofu",
            "sets into white blocks when warm soy milk coagulates",
            "absorbs marinade after excess liquid has been pressed out",
        ),
        (
            "sushi",
            "holds sticky grains around seafood in small rolls",
            "pairs thin raw slices with a base seasoned with vinegar",
        ),
    ),
}

CONCEPTS = tuple((kind, *row) for kind, group in _FIELDS.items() for row in group)

CATEGORIES = {
    "bird": (
        "duck eagle pigeon crow goose chicken turkey hawk dove robin owl hen tern crane "
        "cardinal swallow swift kite martin tit"
    ),
    "fruit": (
        "apple banana strawberry grape lemon peach pear cherry mango plum pineapple coconut "
        "avocado lime raspberry fig olive orange date prune"
    ),
    "vehicle": (
        "bus truck taxi bicycle van tractor ambulance motorcycle scooter tram wagon jeep sedan "
        "helicopter ferry yacht canoe airplane submarine tanker"
    ),
    "garment": (
        "coat jacket dress skirt sweater jeans trousers scarf vest blouse gown cloak shorts "
        "socks bra pants bikini hoodie cape uniform"
    ),
    "sport": (
        "football soccer tennis basketball hockey baseball golf rugby volleyball boxing "
        "swimming skiing cycling skating surfing wrestling softball fencing bowling cricket"
    ),
    "number": (
        "seven eight five six ten four three twelve nine eleven fifteen twenty fifty hundred "
        "thousand million billion sixty forty zero"
    ),
    "furniture": (
        "chair sofa desk table bed couch cabinet shelf bench stool cupboard wardrobe chest crib "
        "cot bunk buffet vanity rocker throne"
    ),
    "metal": (
        "gold silver copper iron aluminum steel zinc nickel brass platinum manganese titanium "
        "chromium magnesium lithium uranium lead mercury sodium calcium"
    ),
    "emotion": (
        "joy fear anger sadness love grief shame pride disgust envy delight jealousy hatred "
        "regret relief hope guilt surprise admiration anxiety"
    ),
    "discipline": (
        "physics chemistry biology mathematics economics history psychology sociology "
        "philosophy astronomy geography engineering medicine literature theology ecology "
        "genetics neuroscience anthropology physiology"
    ),
    "disease": (
        "diabetes cancer asthma malaria arthritis influenza tuberculosis pneumonia hepatitis "
        "measles dementia epilepsy leukemia plague obesity migraine depression hypertension "
        "carcinoma sclerosis"
    ),
    "beverage": (
        "coffee tea beer wine soda espresso cider vodka rum whiskey gin cola juice champagne "
        "cocktail cocoa bourbon ale stout sake"
    ),
    "shape": (
        "circle square triangle rectangle sphere cube cone cylinder oval ellipse polygon "
        "pyramid prism diamond spiral arc ring wedge dome disk"
    ),
    "fabric": (
        "cotton silk wool linen denim velvet satin polyester nylon lace fleece canvas suede "
        "jersey mesh felt hemp acrylic leather knit"
    ),
}
CATEGORIES = {k: tuple(v.split()) for k, v in CATEGORIES.items()}


STOP = frozenset(
    """a an the with without that those this these of for or and from in into on
at by before after between beneath through to is are used as who whose which it its
often someone where you your their with aboard during under than when around also""".split()
)


def content(text):
    return [word for word in re.findall("[a-z]+", text.casefold()) if word not in STOP]


# Nonproductive or irregular families occurring in the lists or the review.
_FAMILIES = {
    "baker": "bak",
    "bakery": "bak",
    "librarian": "librar",
    "library": "librar",
    "cashier": "cash",
    "mechanic": "mechan",
    "mechaniz": "mechan",
    "mechanical": "mechan",
    "woolly": "wool",
    "domesticat": "domestic",
    "sweeten": "sweet",
    "army": "arm",
    "hammer": "hammer",
    "poppy": "poppy",
    "fire": "fire",
    "flower": "flower",
    "teeth": "tooth",
    "leaves": "leaf",
    "loaves": "loaf",
    "feet": "foot",
    "children": "child",
    "knives": "knif",
    "wolves": "wolf",
    "calves": "calf",
    "halves": "half",
    "shelves": "shelf",
    "lives": "lif",  # Includes the noun plural of life.
    "wives": "wif",
    "mice": "mous",
    "geese": "goos",
    "men": "man",
    "women": "woman",
    "life": "lif",
    "wife": "wif",
    "people": "person",
    "surgical": "surg",
    "surgeon": "surg",
    "surgery": "surg",
    "greek": "greec",
    "greece": "greec",
    "winery": "vin",
    "wine": "vin",
    "vineyard": "vin",
    # These final letters belong to the base, including in the plurals.
    "corner": "corner",
    "copper": "copper",
    "matter": "matter",
    "magnetite": "magnet",
}


@cache
def stem(word):
    """Fold plurals, verbal -ed/-ing, then agentive -er or adjectival -ly/-y.

    Silent e and doubled consonants often disappear when adding a suffix.
    This conservative inventory check also handles the listed irregular families.
    Short final sequences can also be lexical (for example -er in corner).
    Known exceptions above are preserved. Other homographs remain ambiguous.
    """
    word = word.casefold()
    if word in _FAMILIES:
        return _FAMILIES[word]
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith(("sses", "shes", "ches", "xes", "zes", "oes")):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for endings in (("ing", "ed"), ("er", "ly", "y")):
        if word in _FAMILIES:
            return _FAMILIES[word]
        for suffix in endings:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "ls":
                    word = word[:-1]
                break
    return word.removesuffix("e") if len(word) > 3 else word


# Both variants exclude these item-specific shortcuts at every word position.
_FORBIDDEN_ASSOCIATES = {
    "mechanic": "garage carburetor",
    "dentist": "dental dentistry",
    "pilot": "cockpit aviator",
    "baker": "bakery baguette",
    "plumber": "plumbing plunger",
    "nurse": "nursing bedside",
    "judge": "gavel objection",
    "lawyer": "attorney barrister",
    "tailor": "tailoring seamstress",
    "barber": "barbershop haircut",
    "soldier": "platoon infantry",
    "sailor": "seaman mariner",
    "farmer": "agriculture farmstead",
    "miner": "mining colliery",
    "actor": "acting thespian",
    "singer": "vocalist soprano",
    "dancer": "dancing ballerina",
    "author": "novelist authorship",
    "poet": "poetry sonnet",
    "editor": "editorial proofreading",
    "reporter": "journalist newsroom",
    "photographer": "camera shutter",
    "architect": "blueprint architecture",
    "astronaut": "spacesuit spacewalk",
    "banker": "banking teller",
    "surgeon": "surgery incision scalpel",
    "pharmacist": "pharmacy dispensary",
    "nun": "convent sister nunnery",
    "teacher": "educator teaching",
    "pope": "vatican papal pontiff",
    "referee": "umpire whistle",
    "guard": "sentry watchman",
    "detective": "sleuth gumshoe",
    "cashier": "checkout",
    "waiter": "server",
    "chef": "toque sous",
    "butcher": "abattoir butchery",
    "courier": "messenger dispatch",
    "clown": "circus rednose",
    "magician": "sorcerer wand",
    "horse": "jockey equine",
    "crab": "crabmeat",
    "elephant": "ivory trunk",
    "monkey": "primate simian",
    "seal": "pinniped",
    "lion": "mane pride",
    "tiger": "bengal tigress",
    "leopard": "rosette",
    "mole": "molehill",
    "wolf": "howl lupine",
    "fox": "vixen vulpine",
    "mouse": "mousetrap",
    "panda": "bamboo",
    "lobster": "bisque",
    "spider": "cobweb arachnid",
    "camel": "hump dromedary",
    "llama": "alpaca",
    "slug": "gastropod",
    "goat": "kid billy",
    "sheep": "lamb bleat fleece",
    "pig": "pork swine",
    "cow": "moo moos bovine",
    "deer": "fawn venison buck",
    "bee": "hive honeycomb",
    "rabbit": "warren bunny",
    "squirrel": "acorn",
    "shark": "jaws",
    "squid": "calamari",
    "lizard": "reptile gecko",
    "whale": "baleen cetacean",
    "dolphin": "pod flipper",
    "worm": "earthworm",
    "ant": "anthill",
    "moth": "mothball",
    "flea": "collar",
    "salmon": "sockeye",
    "buffalo": "bison",
    "turtle": "tortoise",
    "frog": "tadpole croak",
    "snake": "serpent hiss",
    "hammer": "mallet",
    "bucket": "pail",
    "drill": "chuck",
    "wrench": "spanner",
    "kettle": "teakettle",
    "pencil": "graphite",
    "needle": "stitch",
    "zipper": "zip",
    "mop": "mopping",
    "rake": "tines",
    "shovel": "spade",
    "ladder": "rung",
    "anchor": "anchorage",
    "compass": "lodestone",
    "clock": "timepiece",
    "mirror": "reflection",
    "comb": "hairbrush",
    "razor": "razorblade",
    "towel": "terrycloth shower",
    "pillow": "pillowcase",
    "blanket": "duvet",
    "curtain": "drape",
    "umbrella": "parasol",
    "wallet": "billfold",
    "suitcase": "baggage luggage carousel",
    "envelope": "mailer",
    "stamp": "postmark",
    "candle": "wick",
    "lantern": "flashlight",
    "battery": "accumulator",
    "magnet": "magnetic",
    "bell": "clapper",
    "balloon": "helium",
    "spoon": "spoonful",
    "helmet": "headgear",
    "glove": "mitten fingerprint",
    "belt": "buckle",
    "button": "buttonhole",
    "library": "librarian",
    "hospital": "infirmary",
    "school": "schoolhouse",
    "museum": "curator",
    "theater": "theatrical",
    "cinema": "cinematic",
    "stadium": "bleachers",
    "airport": "runway",
    "station": "depot",
    "harbor": "breakwater",
    "factory": "manufacturing",
    "warehouse": "warehousing",
    "zoo": "zookeeper",
    "barn": "barnyard",
    "hotel": "concierge",
    "prison": "jail",
    "castle": "moat drawbridge",
    "palace": "palatial",
    "temple": "athena",
    "church": "steeple",
    "mosque": "minaret mecca",
    "monastery": "monk abbot cloister",
    "quarry": "quarrying",
    "garage": "carport",
    "embassy": "ambassador",
    "forest": "woodland",
    "desert": "sahara",
    "island": "isle",
    "beach": "seashore",
    "cave": "cavern stalactite",
    "valley": "dale",
    "canyon": "gorge",
    "mountain": "peak",
    "volcano": "crater lava",
    "glacier": "iceberg",
    "oasis": "mirage",
    "swamp": "marsh",
    "tunnel": "underpass",
    "bridge": "viaduct",
    "cemetery": "headstone graveyard",
    "bread": "baguette",
    "rice": "paddies paddy",
    "pasta": "macaroni spaghetti",
    "pizza": "pepperoni pizzeria",
    "soup": "tureen broth",
    "salad": "vinaigrette",
    "burger": "hamburger",
    "sausage": "bratwurst",
    "steak": "sirloin",
    "bacon": "rasher",
    "garlic": "clove",
    "cheese": "brie cheddar",
    "butter": "churn",
    "yogurt": "lassi",
    "cream": "chantilly",
    "honey": "apiary",
    "sugar": "sucrose",
    "salt": "sodium",
    "ginger": "gingerbread",
    "cereal": "cornflakes",
    "chocolate": "cacao cocoa",
    "candy": "cane confectionery",
    "cookie": "biscuit",
    "cake": "gateau",
    "pie": "pastry",
    "carrot": "carotene",
    "cabbage": "slaw coleslaw",
    "mushroom": "fungus",
    "broccoli": "floret",
    "pickle": "dill cucumber gherkin",
    "jam": "preserves",
    "mustard": "dijon",
    "peanut": "groundnut",
    "almond": "marzipan",
    "pudding": "custard",
    "tofu": "curd soybean",
    "sushi": "nori sashimi",
}

# Both are singular nouns whose base spelling ends in s.
_SINGULAR_S = {"compass", "oasis"}

# Exact (clue target, surface word, associate) collisions from stemming.
_ASSOCIATE_EXCEPTIONS = {
    ("pope", "serves", "server"),  # Serving as head of a church.
    ("rabbit", "many", "mane"),  # Number of exits.
    ("clock", "shows", "shower"),  # Displaying elapsed time.
    ("mirror", "shows", "shower"),  # Displaying a face.
    ("stamp", "showing", "shower"),  # Indicating prior use.
    ("button", "tiny", "tines"),  # Size of the holes.
    ("cream", "can", "cane"),  # Modal verb.
}

# Five initial letters can coincide in words of unrelated origin or meaning.
_PREFIX_EXCEPTIONS = {
    frozenset(("companions", "compass")),  # Social partners and a navigation aid.
    frozenset(("milling", "million")),  # Grinding grain and a numerical quantity.
}


def word_index(words):
    """Index stems and five-letter surface prefixes for the same matching policy."""
    by_stem, by_prefix = defaultdict(set), defaultdict(set)
    for word in words:
        by_stem[stem(word)].add(word)
        if len(word) >= 5:
            by_prefix[word[:5]].add(word)
    return by_stem, by_prefix


def related_words(word, index):
    by_stem, by_prefix = index
    return by_stem.get(stem(word), set()) | {
        other
        for other in by_prefix.get(word[:5], ())
        if frozenset((word, other)) not in _PREFIX_EXCEPTIONS
    }


def content_overlap(text, index):
    """Count distinct source stems matching indexed training content as in validate."""
    return len({stem(w) for w in content(text) if related_words(w, index)})


def validate(concepts=CONCEPTS, categories=CATEGORIES):
    counts = Counter(k for k, *_ in concepts)
    if counts != dict.fromkeys(_FIELDS, 40):
        raise ValueError("Unbalanced concept types")
    if len(categories) != 14 or any(not 14 <= len(ws) <= 20 for ws in categories.values()):
        raise ValueError("Category inventory size")
    targets = [w for _, w, _, _ in concepts]
    for w in targets:
        if w.endswith("s") and w not in _SINGULAR_S:
            raise ValueError(f"Possible plural target: {w}")
        if any(other != w and other.startswith(w) for other in targets):
            raise ValueError(f"Target prefix conflict: {w}")
    vocab = targets + list(categories)
    for category, examples in categories.items():
        if any(stem(category) in w.casefold() for w in examples):
            raise ValueError(f"Category substring in {category}")
        vocab.extend(examples)
    keys = {}
    for w in vocab:
        if not re.fullmatch("[a-z]+", w):
            raise ValueError(f"Expected a single lowercase word: {w}")
        key = stem(w)
        if key in keys:
            raise ValueError(f"Shared vocabulary stem: {keys[key]}, {w}")
        keys[key] = w
    # Recognize transparent compounds when both parts are independent words
    # (black + bird, life + guard). This avoids treating "ant" in "giant"
    # or "carp" in "carpenter" as mentions. Category labels always count.
    surfaces = {w.casefold() for w in vocab}
    words = {w for _, _, a, b in concepts for w in content(a + " " + b)} | surfaces
    labels = {w.casefold() for w in categories}

    def embedded(token):
        token = token.casefold()
        parts = {label for label in labels if label in token and label != token}
        for cut in range(2, len(token) - 1):
            left, right = token[:cut], token[cut:]
            if left in words and right in words:
                parts.update({left, right} & surfaces)
        return parts

    same_type = {w: {t for k, t, _, _ in concepts if k == kind} for kind, w, _, _ in concepts}
    for w in vocab:
        parts = embedded(w)
        parts -= same_type.get(w, set())  # Allow same-type compounds such as cake and pancake.
        if parts:
            raise ValueError(f"Embedded vocabulary in {w}: {sorted(parts)}")
    vocabulary_index = word_index(vocab)
    associates_by_type = defaultdict(lambda: defaultdict(set))
    for kind, target, _, _ in concepts:
        for associate in _FORBIDDEN_ASSOCIATES.get(target, "").split():
            associates_by_type[kind][stem(associate)].add(associate)
    seen = set()
    for kind, word, a, b in concepts:
        for clue in (a, b):
            if clue.casefold() in seen:
                raise ValueError(f"Duplicate description: {word}")
            seen.add(clue.casefold())
            words_in_clue = re.findall("[a-z]+", clue.casefold())
            if not content(clue) or "someone" in words_in_clue:
                raise ValueError(f"Empty content or receiver filler: {word}")
            leaks = {hit for w in words_in_clue for hit in related_words(w, vocabulary_index)}
            leaks.update(part for w in words_in_clue for part in embedded(w))
            if leaks:
                raise ValueError(f"Vocabulary leak in {word}: {sorted(leaks)}")
            for token in words_in_clue:
                for associate in associates_by_type[kind].get(stem(token), ()):
                    if (word, token, associate) not in _ASSOCIATE_EXCEPTIONS:
                        raise ValueError(f"Forbidden associate: {word}: {token} ({associate})")
        index = word_index(content(b))
        overlap = {w for w in content(a) if related_words(w, index)}
        if overlap:
            raise ValueError(f"Shared content in {word}: {sorted(overlap)}")
    opening_types = defaultdict(set)
    opening_counts = Counter()
    for kind in counts:
        a, b = zip(*[(x, y) for k, _, x, y in concepts if k == kind], strict=True)
        openings = [Counter(s.lower().split()[0] for s in group) for group in (a, b)]
        if any(counter.total() < 4 * max(counter.values()) for counter in openings):
            raise ValueError(f"Concentrated opening in {kind}")
        if any(openings[0][w] != openings[1][w] for w in ("a", "an", "the")):
            raise ValueError(f"Article imbalance in {kind}")
        for opening in openings[0] | openings[1]:
            if abs(openings[0][opening] - openings[1][opening]) > 2:
                raise ValueError(f"Variant opening imbalance in {kind}: {opening}")
            opening_types[opening].add(kind)
        opening_counts.update(openings[0] + openings[1])
        lengths = [sum(len(s.split()) for s in group) for group in (a, b)]
        if abs(lengths[0] - lengths[1]) > len(a) / 2:
            raise ValueError(f"Length imbalance in {kind}")
    for opening, kinds in opening_types.items():
        if opening_counts[opening] >= 3 and len(kinds) == 1:
            raise ValueError(f"Type-specific opening: {opening}")
