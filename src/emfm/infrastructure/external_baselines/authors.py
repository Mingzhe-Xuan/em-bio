"""Ordered installation of immutable R authors into the task library."""


def installation_plan(group):
    weighted=('truncnorm','etrunct','squarem','invgamma','mixsqp','ashr','qvalue','vashr')
    plans={'bayesprism':('bayesprism',),'weighted':weighted,'blend':weighted+('blend',),
           'all':('bayesprism',)+weighted+('blend',)}
    if group not in plans:raise ValueError('Unknown fixed author installation group')
    return plans[group]
