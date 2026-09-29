"""Write the grip specs for the Offset Maker benchmark objects.

Hand space: +X along the fingers, -Y out of the palm, -Z toward the thumb.
Object-local coordinates come from the harvested meshes (slice profiles).
The Amontillado Bottle is the owner's accepted reference and gets no spec.
Tin Can and Coffee Cup specs are maintained by hand in specs/.
"""
import json
from pathlib import Path

SPECS = Path(__file__).resolve().parents[1] / 'specs'
D = [0.34, 0, -0.94]            # power-grip diagonal across the palm (radial end)
PINCH = [9.1, -4.0, -3.8]       # between thumb and index pads
EDGE_UP = [0, -0.3, -0.95]      # from finger pads toward the thumb pad in an edge pinch
WEB = [5.0, -1.3, -3.3]         # thumb-index web, where a pen or fork handle rests
ALL5 = {'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'contact'}
TRIPOD = {'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'relaxed', 'pinky': 'relaxed'}
PINCH2 = {'thumb': 'contact', 'index': 'contact', 'middle': 'relaxed', 'ring': 'relaxed', 'pinky': 'relaxed'}
ANY4 = {'index': 'any', 'middle': 'any', 'ring': 'any', 'pinky': 'any'}


def power(radius):
    return [6.4, round(-1.2 - radius, 2), -0.4]


def axis(obj, hand, tol, symmetric=False):
    return {'object': obj, 'hand': hand, 'tolerance_deg': tol, 'symmetric': symmetric}


SPEC_LIST = [
    dict(form_id='0011EA93', name='Beer', grip='power_wrap', intent='Drinking grip on the neck, mouth up and free.',
         fingers=ALL5, wrap=True, palm='contact', thumb_opposition=True,
         axes=[axis([0, 0, 1], D, 15)], anchor=[0, 0, 16.5], anchor_hand=power(1.4), anchor_range=2.0,
         keep_free=[{'point': [0, 0, 21.3], 'radius': 1.2}]),
    dict(form_id='000211CC', name='Coffee Pot', grip='handle_power',
         intent='Fist around the side handle bar, fingers through the gap, pot upright, ready to pour.',
         fingers=ALL5, contact_segments=ANY4, wrap=True, palm='contact', thumb_opposition=True,
         axes=[axis([0, 0, 1], [0, 0, -1], 20), axis([0, 1, 0], [0, 1, 0], 30)],
         anchor=[0, 11.3, 13.5], anchor_hand=power(0.6), anchor_range=3.0),
    dict(form_id='00020199', name='Tea Kettle', grip='top_handle',
         intent='Overhand grip on the top handle, kettle upright below the hand, spout free.',
         fingers=ALL5, contact_segments=ANY4, wrap=True, palm='contact', thumb_opposition=True,
         axes=[axis([0, 1, 0], D, 25, True), axis([0, 0, 1], [0, 1, 0], 30)],
         anchor=[2.4, 0.5, 15.4], anchor_hand=power(0.6), anchor_range=2.5,
         keep_free=[{'point': [0, 10.8, 6], 'radius': 1.8}]),
    dict(form_id='0003D3A6', name='Sauce Pan', grip='handle_power',
         intent='Overhand power grip on the long handle, pan level and extending past the thumb side.',
         fingers=ALL5, wrap=True, palm='contact', thumb_opposition=True,
         axes=[axis([0, 1, 0], D, 20), axis([0, 0, 1], [0, 1, 0], 30)],
         anchor=[0, -13.5, 7.0], anchor_hand=power(1.0), anchor_range=2.5),
    dict(form_id='0003D3A5', name='Frying Pan', grip='handle_power',
         intent='Overhand power grip on the flat handle, pan level and extending past the thumb side.',
         fingers=ALL5, wrap=True, palm='contact', thumb_opposition=True,
         axes=[axis([0, 1, 0], D, 20), axis([0, 0, 1], [0, 1, 0], 30)],
         anchor=[0, -17.5, 3.5], anchor_hand=power(1.0), anchor_range=2.5),
    dict(form_id='00059ABA', name='Cooking Pot', grip='lug_hook',
         intent='Fingers hooked under one side lug, thumb on top of it, pot upright beside the hand.',
         fingers=ALL5, contact_segments=ANY4, palm='free',
         axes=[axis([0, 0, 1], [0, 0, -1], 35), axis([0, 1, 0], [0, 1, 0], 35)],
         anchor=[0, 13.4, 18.0], anchor_hand=[8.8, -2.2, -0.5], anchor_range=3.0,
         touch=[{'finger': 'thumb', 'point': [0, 13.4, 18.7], 'radius': 1.5, 'side': {'axis': [0, 0, 1], 'above': 18.5}},
                {'finger': 'index', 'point': [0, 13.4, 17.4], 'radius': 1.5, 'side': {'axis': [0, 0, 1], 'below': 17.6}},
                {'finger': 'middle', 'point': [0, 13.4, 17.4], 'radius': 2.0, 'side': {'axis': [0, 0, 1], 'below': 17.6}}]),
    dict(form_id='00059A80', name='Metal Bucket', grip='hook',
         intent='Hook grip on the wire bail, thumb relaxed, bucket hanging below.',
         fingers={'thumb': 'relaxed', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'contact'},
         relaxed_curl=0.7, contact_segments=ANY4, palm='free',
         axes=[axis([0, 1, 0], D, 25, True)], anchor=[-10.2, 0, 30.8], anchor_hand=[9.5, -2.2, -0.5], anchor_range=2.5),
    dict(form_id='000488DD', name='Small Dinner Plate', grip='rim_pinch',
         intent='Thumb on the top face near the rim, index and middle under the rim, plate extending away from the hand.',
         fingers=TRIPOD, contact_segments={'index': 'any', 'middle': 'any'}, palm='clear',
         axes=[axis([0, 0, 1], EDGE_UP, 45), axis([1, 0, 0], [-1, 0, 0], 35)],
         anchor=[8.8, 0, 0], anchor_hand=PINCH, anchor_range=3.0,
         touch=[{'finger': 'thumb', 'point': [8.3, 0, 0.6], 'radius': 1.8, 'side': {'axis': [0, 0, 1], 'above': 0.1}},
                {'finger': 'index', 'point': [8.3, 0, -0.9], 'radius': 2.5, 'side': {'axis': [0, 0, 1], 'below': -0.4}},
                {'finger': 'middle', 'point': [8.3, 0, -0.9], 'radius': 3.0, 'side': {'axis': [0, 0, 1], 'below': -0.4}}]),
    dict(form_id='00059A82', name='Cafeteria Tray', grip='edge_pinch',
         intent='Edge grip on the long side, thumb on top, fingers underneath, tray extending away.',
         fingers={'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'relaxed'},
         contact_segments={'index': 'any', 'middle': 'any', 'ring': 'any'}, palm='clear',
         axes=[axis([0, 0, 1], EDGE_UP, 45), axis([0, 1, 0], [-1, 0, 0], 35)],
         anchor=[0, 11.6, 1.0], anchor_hand=PINCH, anchor_range=3.0,
         touch=[{'finger': 'thumb', 'point': [0, 10.5, 2.0], 'radius': 2.0, 'side': {'axis': [0, 0, 1], 'above': 1.4}},
                {'finger': 'index', 'point': [0, 10.5, 0], 'radius': 2.5, 'side': {'axis': [0, 0, 1], 'below': 0.4}},
                {'finger': 'middle', 'point': [0, 10.5, 0], 'radius': 3.0, 'side': {'axis': [0, 0, 1], 'below': 0.4}}]),
    dict(form_id='0022579F', name='Clipboard', grip='edge_pinch',
         intent='Edge grip on a long side, thumb on the face, fingers behind.',
         fingers={'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'relaxed'},
         contact_segments={'index': 'any', 'middle': 'any', 'ring': 'any'}, palm='clear',
         axes=[axis([0, 0, 1], EDGE_UP, 45), axis([1, 0, 0], [-1, 0, 0], 35)],
         anchor=[7.8, -1.0, 0.2], anchor_hand=PINCH, anchor_range=3.0,
         touch=[{'finger': 'thumb', 'point': [7.0, -1.0, 0.4], 'radius': 2.0, 'side': {'axis': [0, 0, 1], 'above': 0.3}},
                {'finger': 'index', 'point': [7.0, -1.0, 0], 'radius': 2.5, 'side': {'axis': [0, 0, 1], 'below': 0.1}},
                {'finger': 'middle', 'point': [7.0, -1.0, 0], 'radius': 3.0, 'side': {'axis': [0, 0, 1], 'below': 0.1}}]),
    dict(form_id='0015799C', name='Burnt Book', grip='edge_web',
         intent='Side edge seated deep in the thumb web, thumb on the front cover, fingers flat on the back cover.',
         fingers=ALL5, contact_segments=ANY4, palm='free', prior_weight=0.3,
         axes=[axis([0, 0, 1], EDGE_UP, 40), axis([1, 0, 0], [-1, 0, 0], 35)],
         anchor=[12.0, 1.0, 1.5], anchor_hand=[6.6, -2.2, -3.0], anchor_range=3.0,
         touch=[{'finger': 'thumb', 'point': [10.0, 1.0, 3.1], 'radius': 3.0, 'side': {'axis': [0, 0, 1], 'above': 2.4}},
                {'finger': 'index', 'point': [9.0, 1.0, 0], 'radius': 3.5, 'side': {'axis': [0, 0, 1], 'below': 0.7}},
                {'finger': 'middle', 'point': [9.0, 1.0, 0], 'radius': 4.0, 'side': {'axis': [0, 0, 1], 'below': 0.7}}]),
    dict(form_id='00023C32', name='Ceramic Bowl', grip='support',
         intent='Bowl resting on the palm, fingers up the outside wall, opening up and free.',
         fingers=ALL5, contact_segments={'thumb': 'any', **ANY4}, palm='contact',
         axes=[axis([0, 0, 1], [0, -1, 0], 20)], anchor=[0, 0, 0], anchor_hand=[6.0, -1.3, -0.2], anchor_range=2.5,
         prior_weight=0.0,
         keep_free=[{'point': [0, 0, 5.0], 'radius': 4.8}]),
    dict(form_id='00140D99', name='Pen', grip='tripod',
         intent='Writing grip: thumb and index pads near the tip end, pen resting on the middle finger, tip forward.',
         fingers=TRIPOD, contact_segments={'middle': 'any'}, palm='clear',
         axes=[axis([0, -1, 0], [0.8, -0.4, -0.45], 30)], anchor=[0, -3.5, 0], anchor_hand=PINCH, anchor_range=2.5,
         pins=[{'object_point': [0, 6.5, 0], 'hand_point': WEB, 'radius': 1.2}]),
    dict(form_id='00059AB5', name='Cigarette', grip='pinch', intent='Thumb-index pinch near one end.',
         fingers=PINCH2, relaxed_curl=0.7, palm='clear', thumb_opposition=True,
         axes=[], anchor=[1.6, 0, 0], anchor_hand=PINCH, anchor_range=2.0),
    dict(form_id='000C1897', name='Fusion Cell', grip='tripod', intent='Three-finger precision grip on the cell body.',
         fingers=TRIPOD, palm='clear', thumb_opposition=True,
         axes=[], anchor=[0, 0, 2.85], anchor_hand=PINCH, anchor_range=2.5),
    dict(form_id='0005821A', name='Pack of Cigarettes', grip='box_pinch',
         intent='Thumb on one broad face, index and middle on the other.',
         fingers=TRIPOD, contact_segments={'middle': 'any'}, palm='clear', thumb_opposition=True,
         axes=[axis([0, 1, 0], EDGE_UP, 40, True)], anchor=[0, 0, 5.2], anchor_hand=PINCH, anchor_range=2.5),
    dict(form_id='0002FBF7', name='Dandy Boy Apples', grip='box_end',
         intent='Palm on the box end, thumb and fingers across the narrow width.',
         fingers=ALL5, contact_segments={'thumb': 'any', **ANY4}, palm='contact', thumb_opposition=True,
         axes=[axis([0, 1, 0], [0, 1, 0], 25), axis([1, 0, 0], [0, 0, 1], 30, True)],
         anchor=[0, 6.6, 4.1], anchor_hand=[6.0, -1.3, -0.2], anchor_range=2.5,
         touch=[{'finger': 'thumb', 'point': [-4.3, 4.0, 4.1], 'radius': 3.0, 'side': {'axis': [1, 0, 0], 'below': -3.6}},
                {'finger': 'index', 'point': [4.3, 4.0, 4.1], 'radius': 3.0, 'side': {'axis': [1, 0, 0], 'above': 3.6}}]),
    dict(form_id='0004D1F7', name='Wrench', grip='handle_power', intent='Power grip on the shaft, jaw free.',
         fingers=ALL5, wrap=True, palm='contact', thumb_opposition=True,
         axes=[axis([0, 1, 0], D, 20, True), axis([0, 0, 1], [0, 1, 0], 35, True)],
         anchor=[0, 0, -0.5], anchor_hand=power(0.7), anchor_range=2.5),
    dict(form_id='0004D1F4', name='Screwdriver', grip='handle_power',
         intent='Power grip on the handle, blade forward past the thumb side.',
         fingers=ALL5, wrap=True, palm='contact', thumb_opposition=True,
         axes=[axis([0, -1, 0], D, 20)], anchor=[0, 0.5, 0], anchor_hand=power(1.4), anchor_range=2.0),
    dict(form_id='0004D1F3', name='Ball-Peen Hammer', grip='handle_power',
         intent='Grip low on the handle, head beyond the thumb side, face pointing forward.',
         fingers=ALL5, wrap=True, palm='contact', thumb_opposition=True,
         axes=[axis([0, -1, 0], D, 20), axis([1, 0, 0], [1, 0, 0], 35, True)],
         anchor=[0, 10.0, 1.2], anchor_hand=power(1.0), anchor_range=2.5),
    dict(form_id='00060E8B', name='Silver Fork', grip='tripod',
         intent='Eating grip: index pad on top of the handle, handle resting on the middle finger, thumb on the side, handle end in the thumb web, tines forward and down.',
         fingers=TRIPOD, contact_segments={'middle': 'any'}, palm='clear',
         axes=[axis([0, -1, 0], [0.8, -0.4, -0.45], 30)], anchor=[0, 4.0, 0.5], anchor_hand=PINCH, anchor_range=2.5,
         touch=[{'finger': 'index', 'point': [0, 3.0, 0.6], 'radius': 1.8, 'side': {'axis': [0, 0, 1], 'above': 0.45}},
                {'finger': 'middle', 'point': [0, 2.0, 0.3], 'radius': 2.2, 'side': {'axis': [0, 0, 1], 'below': 0.35}}],
         pins=[{'object_point': [0, 10.0, 1.2], 'hand_point': WEB, 'radius': 1.2}]),
    dict(form_id='00059A76', name='Baseball', grip='fingertip',
         intent='Fingertips over the ball, thumb opposing, palm off the ball.',
         fingers=ALL5, palm='clear', thumb_opposition=True,
         axes=[], anchor=[0, 0, 0], anchor_hand=[8.3, -4.3, -1.2], anchor_range=2.5),
    dict(form_id='00059B14', name='Teddy Bear', grip='power_wrap', intent='Carry grip around one arm.',
         fingers=ALL5, wrap=True, palm='contact', thumb_opposition=True,
         axes=[axis([1, 0, 0], D, 30, True)], anchor=[11.0, -3.3, 3.0], anchor_hand=power(2.7), anchor_range=2.5),
]


# Recorded-grasp categories (OakInk) whose finger coordination each grip should follow.
PRIOR = {
    '0011EA93': [
        'bottle',
        'cylinder_bottle'
    ],
    '000211CC': [
        'mug',
        'teapot',
        'cup'
    ],
    '00020199': [
        'teapot',
        'mug'
    ],
    '0003D3A6': [
        'knife',
        'mug'
    ],
    '0003D3A5': [
        'knife',
        'mug'
    ],
    '00059ABA': [
        'mug',
        'teapot'
    ],
    '00059A80': [
        'mug'
    ],
    '000488DD': [
        'bowl'
    ],
    '00059A82': [
        'bowl'
    ],
    '0022579F': [
        'all'
    ],
    '0015799C': [
        'all'
    ],
    '00023C32': [
        'bowl'
    ],
    '00140D99': [
        'pen'
    ],
    '00059AB5': [
        'pen'
    ],
    '000C1897': [
        'pen',
        'lotion_pump'
    ],
    '0005821A': [
        'pen',
        'phone'
    ],
    '0002FBF7': [
        'all'
    ],
    '0004D1F7': [
        'knife'
    ],
    '0004D1F4': [
        'knife'
    ],
    '0004D1F3': [
        'knife'
    ],
    '00060E8B': [
        'knife',
        'pen'
    ],
    '00059A76': [
        'all'
    ],
    '00059B14': [
        'cylinder_bottle',
        'bottle'
    ]
}


def main():
    for spec in SPEC_LIST:
        spec['prior'] = PRIOR[spec['form_id']]
        (SPECS / f"{spec['form_id']}.json").write_text(json.dumps(spec, indent=2), encoding='utf-8')
    print(f'{len(SPEC_LIST)} specs written')


if __name__ == '__main__':
    main()
