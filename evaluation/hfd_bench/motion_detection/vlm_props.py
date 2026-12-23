from .vlm_core import TARGET_PROMPT


def props_prompt(query):
    return """IMPORTANT RENDERING FACT: This video intentionally renders ONLY the robot body. Boxes, cups, doors, appliances, tools, crutches, furniture and other objects ARE NOT RENDERED, even during a valid object-interaction action. Do not require an object to be visible and do not return [] solely because it is absent.
Match the OBSERVABLE BODY ACTION implied by the target. Examples are illustrations, not extra requirements:
- Carry/lift an invisible box: arms form a supporting/carrying posture, coordinated reaching or lifting, with bending, rising or walking if the target describes them. Judge one/two hands, low/high and direction when visible.
- Open/close/lock an invisible door: reach toward a handle area, manipulate/turn the hand or arm, and push/pull/swing or retract as appropriate. A single generic arm raise is not sufficient.
- Operate an invisible microwave/appliance: reach toward the appliance area, perform a brief purposeful hand/arm manipulation, then withdraw or continue the manipulation. The appliance need not appear.
- Walk with an invisible crutch or saw an invisible object: judge the characteristic support/step pattern or repeated directed arm strokes, rather than looking for the missing prop.
Do not invent unseen object identity, weight, color or successful physical contact. Do not force every phase in an example: the TARGET decides which body pattern is relevant. The target is not guaranteed to occur.
CRITICAL: Decide whether the movement matches THIS TARGET before selecting timestamps. A hand near the ear/face, a brief hand raise, a lean or a stance shift during listening is not automatically lifting, operating an object, dancing or a new task. Require target-specific body evidence; if visually indistinguishable, return [] rather than labeling generic listening motion.

""" + TARGET_PROMPT.format(query=query)
