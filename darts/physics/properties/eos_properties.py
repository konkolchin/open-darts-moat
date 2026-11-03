import warnings
from collections.abc import Callable

import numpy as np
from dartsflash.dartsflash import (
    DARTSFlash,
    R,  # Gas constant [J/mol.K]
)
from dartsflash.libflash import EoS, VdWP


class EoSProperty:
    """
    Common configuration and flash-result selection for EoS property evaluators.

    A property is evaluated either from a flash result (``flash_ev`` + ``phase_idx`` + ``flash_results_getter``),
    or directly from an EoS object. Both return molar properties of the phase for phase composition x.
    Subclasses define ``calc_flag`` (the ``calc_*`` argument of ``DARTSFlash.get_phase_properties()``),
    ``_from_flash()`` and ``_from_eos()``.
    """

    calc_flag: str = None

    def __init__(
        self,
        flash_ev: DARTSFlash = None,
        phase_idx: int = None,
        flash_results_getter: Callable = None,
        eos: EoS = None,
        root_flag: EoS.RootFlag = EoS.RootFlag.STABLE,
        ions: list = None,
        combined_ions_stoichiometry: list = None,
    ):
        """
        Constructor of EoSProperty object. Option to either provide flash object + phase idx, or EoS object directly.

        :param flash_ev: Flash object -- used only to call its ``.get_phase_properties()``;
                         any correctly-configured Flash/Mixture instance can evaluate
                         properties from a given flash result, not necessarily the one
                         that produced it.
        :type flash_ev: DARTSFlash
        :param phase_idx: Phase index of specified phase in FlashResults
        :type phase_idx: int
        :param flash_results_getter: No-argument callable returning the current flash result
                         (FlashResults or PXFlashResults) to evaluate properties from,
                         e.g. ``lambda: property_container.flash_results``
        :type flash_results_getter: Callable[[], FlashResults | PXFlashResults]
        :param eos: Derived object from :class:`dartsflash.libflash.EoS`
        :type eos: EoS
        :param root_flag: EoS root flag, 0) STABLE, 1) MIN (Liquid), 2) MAX (Vapour); default is STABLE
        :param ions: List of ions, default is None
        :param combined_ions_stoichiometry: List of normalized ion stoichiometry in case they have been lumped in flash output, default is None
        """
        assert (
            flash_ev is not None
            and phase_idx is not None
            and flash_results_getter is not None
        ) or eos is not None, (
            "Specify either flash object + phase idx + flash_results_getter, or an EoS object"
        )
        assert flash_ev is None or isinstance(flash_ev, DARTSFlash), (
            f"flash_ev must be a DARTSFlash instance, got {type(flash_ev).__name__}"
        )
        if flash_ev is not None and eos is not None:
            warnings.warn(
                "Both flash and EoS objects defined, using Flash object", stacklevel=2
            )

        # Flash object and a getter for its current flash result
        self.flash_ev = flash_ev
        self.phase_idx = phase_idx
        self._flash_results_getter = flash_results_getter

        # EoS object and RootFlag
        self.eos = eos
        self.root_flag = root_flag

        # Ions and combined ions
        self.ions = ions
        self.combined_ions_stoichiometry = combined_ions_stoichiometry

    @property
    def flash_results(self):
        """Current flash result, read fresh from flash_results_getter() every access."""
        return self._flash_results_getter()

    def evaluate(self, pressure, temperature, x):
        """
        Evaluates the molar property at given pressure, temperature and phase composition x.

        :param pressure: Pressure in bar
        :type pressure: float
        :param temperature: Temperature in Kelvin
        :type temperature: float
        :param x: Phase composition in mole fractions
        :type x: list
        """
        if self.flash_ev is not None:
            # molar=True: volume, enthalpy and entropy per mole of phase instead of totals scaled by the phase moles
            eos_results = self.flash_ev.get_phase_properties(
                flash_results=self.flash_results,
                phase_idx=self.phase_idx,
                molar=True,
                **{self.calc_flag: True},
            )
            return self._from_flash(eos_results)

        self.eos.set_root_flag(self.root_flag)
        return self._from_eos(pressure, temperature, self._phase_composition(x))

    def _phase_composition(self, x):
        """Phase composition with the lumped ions expanded, if any."""
        if self.combined_ions_stoichiometry is not None:
            return np.append(x[:-1], x[-1] * np.array(self.combined_ions_stoichiometry))
        return x

    def _from_flash(self, eos_results):
        raise NotImplementedError

    def _from_eos(self, pressure, temperature, xi):
        raise NotImplementedError


class EoSDensity(EoSProperty):
    """
    This class evaluates mass density from an EoS, either through Flash or directly from EoS.
    """

    calc_flag = "calc_mass_density"

    def _from_flash(self, eos_results):
        return eos_results.get_phase_mass_density().value  # kg/m3, intensive

    def _from_eos(self, pressure, temperature, xi):
        Mw = np.sum(np.array(xi) * self.eos.get_comp_data().Mw)
        return Mw * 1e-3 / self.eos.V(pressure, temperature, xi)  # kg/m3


class EoSEnthalpy(EoSProperty):
    """
    This class evaluates phase (ideal + residual) enthalpy from an EoS, either through Flash or directly from EoS.
    """

    calc_flag = "calc_enthalpy"

    def _from_flash(self, eos_results):
        return eos_results.get_phase_enthalpy().value * R  # J/mol == kJ/kmol

    def _from_eos(self, pressure, temperature, xi):
        return self.eos.H(pressure, temperature, xi) * R  # H/R -> J/mol == kJ/kmol


class EoSEntropy(EoSProperty):
    """
    This class evaluates phase (ideal + residual) entropy from an EoS, either through Flash or directly from EoS.
    """

    calc_flag = "calc_entropy"

    def _from_flash(self, eos_results):
        return eos_results.get_phase_entropy().value * R  # J/mol.K == kJ/kmol.K

    def _from_eos(self, pressure, temperature, xi):
        return self.eos.S(pressure, temperature, xi) * R  # S/R -> J/mol.K == kJ/kmol.K


class EoSFugacity(EoSProperty):
    """
    This class evaluates component fugacity coefficients from an EoS, either through Flash or directly from EoS.
    """

    calc_flag = "calc_fugacity"

    def _from_flash(self, eos_results):
        return eos_results.get_phase_fugacity().value

    def _from_eos(self, pressure, temperature, xi):
        return self.eos.lnphi(pressure, temperature, xi)


class VdWPDensity:
    """
    This class can evaluate hydrate density (molar volume) from a Van der Waals-Platteeuw EoS (VdWP) object.
    """

    def __init__(self, eos: VdWP, Mw: list, xH: list = None):
        """
        :param eos: Derived object from :class:`dartsflash.libflash.VdWP`
        :type eos: VdWP
        :param Mw: Molar weights of components [g/mol]
        :type Mw: list
        :param xH: Hydrate composition xH, default is None for which it evaluates hydrate composition from EoS
        :type xH: list
        """
        self.eos = eos
        self.xH = xH
        self.Mw = Mw

    def evaluate(self, pressure, temperature, x: list = None):
        """
        Evaluates the VdWP EoS for molar volume at given pressure, temperature and composition x.
        If xH has been provided in constructor, it takes this composition. Otherwise, it evaluates the EoS for composition.
        Calculates mixture molar weight MW and translates molar volume (m3/mol) to density (kg/m3)

        :param pressure: Pressure in bar
        :type pressure: float
        :param temperature: Temperature in Kelvin
        :type temperature: float
        :param x: Phase composition in mole fractions/mole numbers
        :type x: list

        :returns: Phase density in kg/m3
        :rtype: float
        """
        X = self.xH if self.xH is not None else x
        MW = np.sum(X * np.array(self.Mw)) * 1e-3  # kg/mol

        return MW / self.eos.V(pressure, temperature, X)  # kg/mol / mol/m3


class VdWPEnthalpy:
    """
    This class can evaluate hydrate phase enthalpy. It evaluates ideal gas enthalpy and VdWP-derived residual enthalpy.
    """

    def __init__(self, eos: VdWP, xH: list = None):
        """
        :param eos: Derived object from :class:`dartsflash.libflash.VdWP`
        :type eos: VdWP
        :param xH: Hydrate composition xH, default is None for which it evaluates hydrate composition from EoS
        :type xH: list
        """
        self.eos = eos
        self.xH = xH

    def evaluate(self, pressure, temperature, x: list = None):
        """
        Evaluates the VdWP EoS for residual enthalpy given pressure, temperature and composition x.
        Evaluates the ideal gas enthalpy at temperature and composition x.

        If xH has been provided in constructor, it takes this composition. Otherwise, it evaluates the EoS for composition.

        :param pressure: Pressure in bar
        :type pressure: float
        :param temperature: Temperature in Kelvin
        :type temperature: float
        :param x: Phase composition in mole fractions/mole numbers
        :type x: list

        :returns: Phase enthalpy in J/mol
        :rtype: float
        """
        X = self.xH if self.xH is not None else x

        H = self.eos.H(pressure, temperature, X)  # H/R

        if self.xH is not None:
            nH = self.xH[0] / self.xH[1]
            return H * (nH + 1.0) * R
        else:
            return H * R
