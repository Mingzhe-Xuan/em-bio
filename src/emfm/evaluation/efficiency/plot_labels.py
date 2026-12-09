"""Place point identifiers without moving the measured coordinates."""
import math


def annotate_points(ax, points):
    """Greedy fixed-order placement in rendered coordinates with leader lines."""
    from matplotlib.text import Text
    figure=ax.figure;figure.canvas.draw();renderer=figure.canvas.get_renderer()
    accepted=[];annotations=[]
    anchors=[ax.transData.transform((x,y)) for _,x,y in points]
    candidates=[(radius*math.cos(angle),radius*math.sin(angle))
                for radius in [6,14,24,36,50,68,88,110]
                for angle in [math.pi/4,3*math.pi/4,-math.pi/4,-3*math.pi/4,
                              math.pi/2,-math.pi/2,0,math.pi]]
    for label,x,y in points:
        for dx,dy in candidates:
            annotation=ax.annotate(label,(x,y),xytext=(dx,dy),textcoords='offset points',
                                   fontsize=7,ha='center',va='center',
                                   arrowprops=dict(arrowstyle='-',linewidth=.4,color='0.5'),
                                   annotation_clip=False)
            # Annotation.get_window_extent also includes the leader line. Only
            # the text box determines label collisions and axes containment.
            annotation.update_positions(renderer)
            bounds=Text.get_window_extent(annotation,renderer=renderer).expanded(1.15,1.2)
            marker_overlap=any(bounds.x0-3<=px<=bounds.x1+3 and bounds.y0-3<=py<=bounds.y1+3 for px,py in anchors)
            if (ax.bbox.contains(bounds.x0,bounds.y0) and ax.bbox.contains(bounds.x1,bounds.y1)
                    and not marker_overlap and not any(bounds.overlaps(prior) for prior in accepted)):
                accepted.append(bounds);annotations.append(annotation);break
            annotation.remove()
        else:
            raise ValueError('Point labels require more plot space; measurements are unchanged')
    return annotations
