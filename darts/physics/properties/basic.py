import numpy as np


class ConstFunc:
    def __init__(self, value):
        self.value = value

    def evaluate(self, dummy1=0, dummy2=0, dummy3=0, dummy4=0):
        return self.value


class PhaseRelPerm:
    def __init__(self, phase, swc=0.0, sgr=0.0, kre=1.0, n=2.0):
        self.phase = phase

        self.Swc = swc
        self.Sgr = sgr
        if phase == "oil":
            self.kre = kre
            self.sr = swc
            self.sr1 = sgr
            self.n = n
        elif phase == 'gas':
            self.kre = kre
            self.sr = sgr
            self.sr1 = swc
            self.n = n
        else:  # water
            self.kre = kre
            self.sr = sgr
            self.sr1 = swc
            self.n = n

    def evaluate(self, sat):
        if sat >= 1 - self.sr1:
            kr = self.kre
        elif sat <= self.sr:
            kr = 0
        else:
            # general Brooks-Corey
            kr = self.kre * ((sat - self.sr) / (1 - self.Sgr - self.Swc)) ** self.n

        return kr


class PhaseRelPerm_VG:  # Van Genuchten
    def __init__(self, phase, swc=0.20, sgr=0, kre=1.0, n=4.367):
        self.phase = phase
        self.Swc = swc
        self.Sgr = sgr
        if phase == "oil":
            self.kre = kre
            self.sr = swc
            self.sr1 = sgr
            self.n = n
            self.m = 1 - 1 / n
        elif phase == 'gas':
            self.kre = kre
            self.sr = sgr
            self.sr1 = swc
            self.n = n
            self.m = 1 - 1 / n
        else:  # water
            self.kre = 1
            self.sr = 0
            self.sr1 = 0
            self.n = n
            self.m = 1 - 1 / n

    def evaluate(self, sat):
        if self.phase == "oil":
            Se = (sat - self.Swc) / (1 - self.Sgr - self.Swc)
            if sat >= 1 - self.sr1:
                kr = self.kre
            elif sat <= self.sr:
                kr = 0
            else:
                kr = np.sqrt(Se) * (1 - (1 - Se ** (1 / self.m)) ** self.m) ** 2

        elif self.phase == 'gas':
            Se = ((1 - sat) - self.Swc) / (1 - self.Sgr - self.Swc)
            if sat >= 1 - self.sr1:
                kr = self.kre
            elif sat <= self.sr:
                kr = 0
            else:
                kr = (1 - Se) ** (1 / 3) * (1 - Se ** (1 / self.m)) ** (2 * self.m)
        return kr


class CapillaryPressure:
    def __init__(self, nph=2, p_entry=0, swc=0, labda=2):
        self.nph = nph
        self.swc = swc
        self.p_entry = p_entry
        self.labda = labda
        self.eps = 1e-3

    def evaluate(self, sat):
        '''
        default evaluator of capillary pressure Pc based on pow
        :param sat: saturation
        :return: Pc
        '''
        if self.nph > 1:
            Se = (sat[1] - self.swc) / (1 - self.swc)
            if Se < self.eps:
                Se = self.eps
            pc = self.p_entry * Se ** (-1 / self.labda)

            Pc = np.zeros(self.nph, dtype=object)
            Pc[1] = pc
        else:
            Pc = [0.0]
        return Pc


class CapillaryPressure_VG:  # Van Genuchten
    def __init__(
        self, nph=2, p_entry=0, swc=0, labda=3.3e-6, n=4.367
    ):  # [labda [Pa^-1]]
        self.nph = nph
        self.swc = swc
        self.p_entry = p_entry
        self.labda = labda
        self.eps = 1e-3
        self.n = n
        self.m = 1 - 1 / n

    def evaluate(self, sat):
        '''
        default evaluator of capillary pressure Pc based on pow
        :param sat: saturation
        :return: Pc
        '''
        Se = (sat - self.swc) / (1 - self.swc)
        if Se < self.eps:
            Se = self.eps
        pc = 1 / self.labda * (Se ** (-1 / self.m) - 1) ** (1 / self.n)
        Pc = np.zeros(self.nph, dtype=object)
        Pc[1] = pc
        return Pc


class RockCompactionEvaluator:
    def __init__(self, pref=1.0, compres=1.45e-5):
        self.Pref = pref
        self.compres = compres

    def evaluate(self, pressure):
        return 1.0 + self.compres * (pressure - self.Pref)


class Tortuosity:
    """
    Tortuosity factor tau_j of a fluid phase, set per phase in
    ``PropertyContainer.tortuosity_ev``: the super engines weight the molecular diffusion
    of phase j with poro * phi_f * s_j * tau_j. The base class is tau_j = 1 (no
    tortuosity). Isothermal physics only: in thermal physics the engines weight the heat
    conduction of the phase with the same operator. The chemistry physics does not
    support it.
    """

    def evaluate(self, sat, phi_f):
        """
        :param sat: saturation s_j of the phase
        :type sat: float
        :param phi_f: fluid fraction of the pore volume, 1 - sum of the solid fractions
        :type phi_f: float
        :returns: tortuosity factor tau_j
        :rtype: float
        """
        return 1.0


class TortuosityPowerLaw(Tortuosity):
    """
    tau_j = tau0 * (poro * phi_f)^(m - 1) * s_j^(n - 1), which gives the effective
    diffusion coefficient tau0 * D * (poro * phi_f)^m * s_j^n: m = 4/3 and n = 10/3 for
    Millington and Quirk (1961), the cementation and saturation exponents for Archie's
    law.
    """

    def __init__(self, m=1.0, n=1.0, poro=1.0, tau0=1.0):
        """
        :param m: exponent of the fluid-filled porosity poro * phi_f
        :type m: float
        :param n: exponent of the phase saturation
        :type n: float
        :param poro: porosity of the rock, which the operators do not know; with 1,
            tau_j depends on the porosity through phi_f only
        :type poro: float
        :param tau0: constant factor
        :type tau0: float
        """
        self.m, self.n, self.poro, self.tau0 = m, n, poro, tau0

    def evaluate(self, sat, phi_f):
        phi = max(self.poro * phi_f, 0.0)
        return self.tau0 * phi ** (self.m - 1.0) * max(sat, 0.0) ** (self.n - 1.0)


class TortuosityRelPerm(Tortuosity):
    """
    tau_j = tau0 * k_rj(s_j) / s_j: the diffusion of the phase follows its relative
    permeability and stops where the phase is immobile.
    """

    def __init__(self, rel_perm_ev, tau0=1.0):
        """
        :param rel_perm_ev: relative permeability of the phase, ``evaluate(sat)``
        :type rel_perm_ev: object
        :param tau0: constant factor
        :type tau0: float
        """
        self.rel_perm_ev, self.tau0 = rel_perm_ev, tau0

    def evaluate(self, sat, phi_f):
        return self.tau0 * self.rel_perm_ev.evaluate(sat) / sat if sat > 0 else 0.0
