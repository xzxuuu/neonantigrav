# lab 92: recompute the page's Heegner spotlight table (page values are in labs/class_field_heegner_viz.html)
from decimal import Decimal as D,getcontext
getcontext().prec=50
pi=D('3.14159265358979323846264338327950288419716939937510582097494459')
for d,c in [(7,15),(11,32),(19,96),(43,960),(67,5280),(163,640320)]:
    e=(pi*D(d).sqrt()).exp();t=D(c**3+744);print(d,str(e)[:30],t,f'diff {float(t-e):.4e}')
