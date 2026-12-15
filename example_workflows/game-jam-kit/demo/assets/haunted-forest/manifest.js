// The manifest as a script, for pages opened from disk (file:// cannot fetch JSON).
(window.ASSET_PACKS = window.ASSET_PACKS || {})["haunted_forest"] = {
 "format": "pixel-art-asset-pack",
 "version": 1,
 "name": "haunted forest",
 "image": "atlas.png",
 "size": [
  512,
  244
 ],
 "padding": 1,
 "extrude": 0,
 "assets": [
  {
   "name": "hero",
   "group": "hero",
   "kind": "views",
   "frames": [
    {
     "x": 401,
     "y": 1,
     "w": 32,
     "h": 32,
     "label": "front"
    },
    {
     "x": 435,
     "y": 1,
     "w": 32,
     "h": 32,
     "label": "left"
    },
    {
     "x": 469,
     "y": 1,
     "w": 32,
     "h": 32,
     "label": "right"
    },
    {
     "x": 1,
     "y": 41,
     "w": 32,
     "h": 32,
     "label": "back"
    }
   ]
  },
  {
   "name": "hero_idle",
   "group": "hero",
   "kind": "animation",
   "frames": [
    {
     "x": 35,
     "y": 41,
     "w": 32,
     "h": 32
    },
    {
     "x": 69,
     "y": 41,
     "w": 32,
     "h": 32
    },
    {
     "x": 103,
     "y": 41,
     "w": 32,
     "h": 32
    },
    {
     "x": 137,
     "y": 41,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 6.0
  },
  {
   "name": "ghost",
   "group": "enemies",
   "kind": "sprites",
   "frames": [
    {
     "x": 171,
     "y": 41,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "goblin",
   "group": "enemies",
   "kind": "sprites",
   "frames": [
    {
     "x": 205,
     "y": 41,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "mushroom",
   "group": "enemies",
   "kind": "sprites",
   "frames": [
    {
     "x": 239,
     "y": 41,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "bat",
   "group": "enemies",
   "kind": "sprites",
   "frames": [
    {
     "x": 273,
     "y": 41,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "ghost_idle",
   "group": "enemies",
   "kind": "animation",
   "frames": [
    {
     "x": 307,
     "y": 41,
     "w": 32,
     "h": 32
    },
    {
     "x": 341,
     "y": 41,
     "w": 32,
     "h": 32
    },
    {
     "x": 375,
     "y": 41,
     "w": 32,
     "h": 32
    },
    {
     "x": 409,
     "y": 41,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 6.0
  },
  {
   "name": "goblin_idle",
   "group": "enemies",
   "kind": "animation",
   "frames": [
    {
     "x": 443,
     "y": 41,
     "w": 32,
     "h": 32
    },
    {
     "x": 477,
     "y": 41,
     "w": 32,
     "h": 32
    },
    {
     "x": 1,
     "y": 75,
     "w": 32,
     "h": 32
    },
    {
     "x": 35,
     "y": 75,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 6.0
  },
  {
   "name": "mushroom_idle",
   "group": "enemies",
   "kind": "animation",
   "frames": [
    {
     "x": 69,
     "y": 75,
     "w": 32,
     "h": 32
    },
    {
     "x": 103,
     "y": 75,
     "w": 32,
     "h": 32
    },
    {
     "x": 137,
     "y": 75,
     "w": 32,
     "h": 32
    },
    {
     "x": 171,
     "y": 75,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 6.0
  },
  {
   "name": "bat_idle",
   "group": "enemies",
   "kind": "animation",
   "frames": [
    {
     "x": 205,
     "y": 75,
     "w": 32,
     "h": 32
    },
    {
     "x": 239,
     "y": 75,
     "w": 32,
     "h": 32
    },
    {
     "x": 273,
     "y": 75,
     "w": 32,
     "h": 32
    },
    {
     "x": 307,
     "y": 75,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 6.0
  },
  {
   "name": "ghost_t2",
   "group": "enemies",
   "kind": "animation",
   "frames": [
    {
     "x": 341,
     "y": 75,
     "w": 32,
     "h": 32
    },
    {
     "x": 375,
     "y": 75,
     "w": 32,
     "h": 32
    },
    {
     "x": 409,
     "y": 75,
     "w": 32,
     "h": 32
    },
    {
     "x": 443,
     "y": 75,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 6.0
  },
  {
   "name": "goblin_t2",
   "group": "enemies",
   "kind": "animation",
   "frames": [
    {
     "x": 477,
     "y": 75,
     "w": 32,
     "h": 32
    },
    {
     "x": 1,
     "y": 109,
     "w": 32,
     "h": 32
    },
    {
     "x": 35,
     "y": 109,
     "w": 32,
     "h": 32
    },
    {
     "x": 69,
     "y": 109,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 6.0
  },
  {
   "name": "mushroom_t2",
   "group": "enemies",
   "kind": "animation",
   "frames": [
    {
     "x": 103,
     "y": 109,
     "w": 32,
     "h": 32
    },
    {
     "x": 137,
     "y": 109,
     "w": 32,
     "h": 32
    },
    {
     "x": 171,
     "y": 109,
     "w": 32,
     "h": 32
    },
    {
     "x": 205,
     "y": 109,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 6.0
  },
  {
   "name": "bat_t2",
   "group": "enemies",
   "kind": "animation",
   "frames": [
    {
     "x": 239,
     "y": 109,
     "w": 32,
     "h": 32
    },
    {
     "x": 273,
     "y": 109,
     "w": 32,
     "h": 32
    },
    {
     "x": 307,
     "y": 109,
     "w": 32,
     "h": 32
    },
    {
     "x": 341,
     "y": 109,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 6.0
  },
  {
   "name": "ghost_t3",
   "group": "enemies",
   "kind": "animation",
   "frames": [
    {
     "x": 375,
     "y": 109,
     "w": 32,
     "h": 32
    },
    {
     "x": 409,
     "y": 109,
     "w": 32,
     "h": 32
    },
    {
     "x": 443,
     "y": 109,
     "w": 32,
     "h": 32
    },
    {
     "x": 477,
     "y": 109,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 6.0
  },
  {
   "name": "goblin_t3",
   "group": "enemies",
   "kind": "animation",
   "frames": [
    {
     "x": 1,
     "y": 143,
     "w": 32,
     "h": 32
    },
    {
     "x": 35,
     "y": 143,
     "w": 32,
     "h": 32
    },
    {
     "x": 69,
     "y": 143,
     "w": 32,
     "h": 32
    },
    {
     "x": 103,
     "y": 143,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 6.0
  },
  {
   "name": "mushroom_t3",
   "group": "enemies",
   "kind": "animation",
   "frames": [
    {
     "x": 137,
     "y": 143,
     "w": 32,
     "h": 32
    },
    {
     "x": 171,
     "y": 143,
     "w": 32,
     "h": 32
    },
    {
     "x": 205,
     "y": 143,
     "w": 32,
     "h": 32
    },
    {
     "x": 239,
     "y": 143,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 6.0
  },
  {
   "name": "bat_t3",
   "group": "enemies",
   "kind": "animation",
   "frames": [
    {
     "x": 273,
     "y": 143,
     "w": 32,
     "h": 32
    },
    {
     "x": 307,
     "y": 143,
     "w": 32,
     "h": 32
    },
    {
     "x": 341,
     "y": 143,
     "w": 32,
     "h": 32
    },
    {
     "x": 375,
     "y": 143,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 6.0
  },
  {
   "name": "red_health_potion",
   "group": "items",
   "kind": "sprites",
   "frames": [
    {
     "x": 409,
     "y": 143,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "blue_mana_potion",
   "group": "items",
   "kind": "sprites",
   "frames": [
    {
     "x": 443,
     "y": 143,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "gold_coin",
   "group": "items",
   "kind": "sprites",
   "frames": [
    {
     "x": 477,
     "y": 143,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "silver_key",
   "group": "items",
   "kind": "sprites",
   "frames": [
    {
     "x": 1,
     "y": 177,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "glowing_green_crystal",
   "group": "items",
   "kind": "sprites",
   "frames": [
    {
     "x": 35,
     "y": 177,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "old_spell_book",
   "group": "items",
   "kind": "sprites",
   "frames": [
    {
     "x": 69,
     "y": 177,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "wooden_shield",
   "group": "items",
   "kind": "sprites",
   "frames": [
    {
     "x": 103,
     "y": 177,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "iron_dagger",
   "group": "items",
   "kind": "sprites",
   "frames": [
    {
     "x": 137,
     "y": 177,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "red_apple",
   "group": "items",
   "kind": "sprites",
   "frames": [
    {
     "x": 171,
     "y": 177,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "lit_candle",
   "group": "items",
   "kind": "sprites",
   "frames": [
    {
     "x": 205,
     "y": 177,
     "w": 32,
     "h": 32
    }
   ]
  },
  {
   "name": "red_health_potion_slot",
   "group": "ui",
   "kind": "sprites",
   "frames": [
    {
     "x": 1,
     "y": 1,
     "w": 38,
     "h": 38
    }
   ]
  },
  {
   "name": "blue_mana_potion_slot",
   "group": "ui",
   "kind": "sprites",
   "frames": [
    {
     "x": 41,
     "y": 1,
     "w": 38,
     "h": 38
    }
   ]
  },
  {
   "name": "gold_coin_slot",
   "group": "ui",
   "kind": "sprites",
   "frames": [
    {
     "x": 81,
     "y": 1,
     "w": 38,
     "h": 38
    }
   ]
  },
  {
   "name": "silver_key_slot",
   "group": "ui",
   "kind": "sprites",
   "frames": [
    {
     "x": 121,
     "y": 1,
     "w": 38,
     "h": 38
    }
   ]
  },
  {
   "name": "glowing_green_crystal_slot",
   "group": "ui",
   "kind": "sprites",
   "frames": [
    {
     "x": 161,
     "y": 1,
     "w": 38,
     "h": 38
    }
   ]
  },
  {
   "name": "old_spell_book_slot",
   "group": "ui",
   "kind": "sprites",
   "frames": [
    {
     "x": 201,
     "y": 1,
     "w": 38,
     "h": 38
    }
   ]
  },
  {
   "name": "wooden_shield_slot",
   "group": "ui",
   "kind": "sprites",
   "frames": [
    {
     "x": 241,
     "y": 1,
     "w": 38,
     "h": 38
    }
   ]
  },
  {
   "name": "iron_dagger_slot",
   "group": "ui",
   "kind": "sprites",
   "frames": [
    {
     "x": 281,
     "y": 1,
     "w": 38,
     "h": 38
    }
   ]
  },
  {
   "name": "red_apple_slot",
   "group": "ui",
   "kind": "sprites",
   "frames": [
    {
     "x": 321,
     "y": 1,
     "w": 38,
     "h": 38
    }
   ]
  },
  {
   "name": "lit_candle_slot",
   "group": "ui",
   "kind": "sprites",
   "frames": [
    {
     "x": 361,
     "y": 1,
     "w": 38,
     "h": 38
    }
   ]
  },
  {
   "name": "torch",
   "group": "fx",
   "kind": "animation",
   "frames": [
    {
     "x": 239,
     "y": 177,
     "w": 32,
     "h": 32
    },
    {
     "x": 273,
     "y": 177,
     "w": 32,
     "h": 32
    },
    {
     "x": 307,
     "y": 177,
     "w": 32,
     "h": 32
    },
    {
     "x": 341,
     "y": 177,
     "w": 32,
     "h": 32
    }
   ],
   "fps": 8.0
  },
  {
   "name": "terrain",
   "group": "tiles",
   "kind": "tileset",
   "frames": [
    {
     "x": 375,
     "y": 177,
     "w": 32,
     "h": 32,
     "label": "0"
    },
    {
     "x": 409,
     "y": 177,
     "w": 32,
     "h": 32,
     "label": "1"
    },
    {
     "x": 443,
     "y": 177,
     "w": 32,
     "h": 32,
     "label": "2"
    },
    {
     "x": 477,
     "y": 177,
     "w": 32,
     "h": 32,
     "label": "3"
    },
    {
     "x": 1,
     "y": 211,
     "w": 32,
     "h": 32,
     "label": "4"
    },
    {
     "x": 35,
     "y": 211,
     "w": 32,
     "h": 32,
     "label": "5"
    },
    {
     "x": 69,
     "y": 211,
     "w": 32,
     "h": 32,
     "label": "6"
    },
    {
     "x": 103,
     "y": 211,
     "w": 32,
     "h": 32,
     "label": "7"
    },
    {
     "x": 137,
     "y": 211,
     "w": 32,
     "h": 32,
     "label": "8"
    },
    {
     "x": 171,
     "y": 211,
     "w": 32,
     "h": 32,
     "label": "9"
    },
    {
     "x": 205,
     "y": 211,
     "w": 32,
     "h": 32,
     "label": "10"
    },
    {
     "x": 239,
     "y": 211,
     "w": 32,
     "h": 32,
     "label": "11"
    },
    {
     "x": 273,
     "y": 211,
     "w": 32,
     "h": 32,
     "label": "12"
    },
    {
     "x": 307,
     "y": 211,
     "w": 32,
     "h": 32,
     "label": "13"
    },
    {
     "x": 341,
     "y": 211,
     "w": 32,
     "h": 32,
     "label": "14"
    },
    {
     "x": 375,
     "y": 211,
     "w": 32,
     "h": 32,
     "label": "15"
    }
   ],
   "corners": [
    [
     0,
     0,
     0,
     0
    ],
    [
     1,
     0,
     0,
     0
    ],
    [
     0,
     1,
     0,
     0
    ],
    [
     1,
     1,
     0,
     0
    ],
    [
     0,
     0,
     1,
     0
    ],
    [
     1,
     0,
     1,
     0
    ],
    [
     0,
     1,
     1,
     0
    ],
    [
     1,
     1,
     1,
     0
    ],
    [
     0,
     0,
     0,
     1
    ],
    [
     1,
     0,
     0,
     1
    ],
    [
     0,
     1,
     0,
     1
    ],
    [
     1,
     1,
     0,
     1
    ],
    [
     0,
     0,
     1,
     1
    ],
    [
     1,
     0,
     1,
     1
    ],
    [
     0,
     1,
     1,
     1
    ],
    [
     1,
     1,
     1,
     1
    ]
   ]
  },
  {
   "name": "panel",
   "group": "ui",
   "kind": "ninepatch",
   "frames": [
    {
     "x": 409,
     "y": 211,
     "w": 5,
     "h": 5
    }
   ],
   "insets": [
    2,
    2,
    2,
    2
   ]
  },
  {
   "name": "frame",
   "group": "ui",
   "kind": "ninepatch",
   "frames": [
    {
     "x": 416,
     "y": 211,
     "w": 5,
     "h": 5
    }
   ],
   "insets": [
    2,
    2,
    2,
    2
   ]
  }
 ]
};
