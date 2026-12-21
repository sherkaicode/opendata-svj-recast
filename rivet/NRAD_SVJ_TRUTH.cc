// -*- C++ -*-
//
// NRAD_SVJ_TRUTH: truth-level objects of every event, written as one JSON line per event,
// for the detector-response smearing of final_project/signal (see README.md there).
//
// The objects follow the ATLAS truth containers of the PHYSLITE Open Data, so that the
// response measured there (truth -> reconstructed) can be applied to them:
//   tj   anti-kt R=0.4 jets (pT > 10 GeV, any eta) from visible particles without muons and
//        without prompt electrons and the photons dressing them (as AntiKt4TruthDressedWZJets);
//        flavour label as HadronConeExclTruthLabelID: weakly decaying b (c) hadrons with
//        pT > 5 GeV within dR < 0.3, each given to its nearest jet; else hadronic taus -> 15
//   tlj  anti-kt R=1.0 jets from visible particles without muons, groomed with soft drop
//        (beta = 1, z_cut = 0.1, R0 = 1.0), N-subjettiness tau1..3 with WTA kT axes and the
//        normalised measure (beta = 1, R0 = 1.0) on the groomed jet (as
//        AntiKt10TruthSoftDropBeta100Zcut10Jets Tau*_wta); groomed pT > 50 GeV, |eta| < 3
//   nonint  sum of the momenta of all invisible particles (neutrinos and dark-sector
//        particles; Rivet treats PDG 49xxxxx and 51-53 as invisible), as MET_Truth NonInt
//   dark    the dark-sector (non-neutrino) part of nonint, for checks of r_inv
//   u    unclustered visible momentum: jet inputs with |eta| < 4.9 minus the R=0.4 jets
//        above 10 GeV (the PHYSLITE equivalent is -Int - sum(jets) - sum(prompt electrons))
//   el, mu  prompt leptons dressed with photons within dR < 0.1 (pT > 5 GeV, |eta| < 2.8)
//   tau  prompt hadronic taus: visible momentum and number of charged decay products
//
// Options (rivet -a NRAD_SVJ_TRUTH:OUT=file.jsonl:MINMET=150:MINJET=150):
//   OUT     output file (default nrad_truth.jsonl); a summary is written to OUT.summary.json.
//           Give a file name without "/" and run rivet in the output folder: the rivet script
//           ends an option value at the first "/" when it checks the analysis name, so
//           OUT=/some/path/file.jsonl makes it report "not a known Rivet analysis".
//   MINMET  events are written only if |nonint| > MINMET GeV (default 150)
//   MINJET  ... and the leading R=0.4 jet has pT > MINJET GeV (default 150); -1 and -1 write every event
//
// Units: GeV; phi in (-pi, pi].

#include "Rivet/Analysis.hh"
#include "Rivet/AnalysisHandler.hh"   // handler().defaultWeightIndex(): Analysis.hh only forward-declares it
#include "Rivet/Projections/FinalState.hh"
#include "Rivet/Projections/VetoedFinalState.hh"
#include "Rivet/Projections/PromptFinalState.hh"
#include "Rivet/Projections/LeptonFinder.hh"
#include "Rivet/Projections/FastJets.hh"
#include "Rivet/Projections/HeavyHadrons.hh"
#include "Rivet/Projections/TauFinder.hh"
#include "fastjet/contrib/SoftDrop.hh"
#include "fastjet/contrib/Nsubjettiness.hh"
#include <array>
#include <cmath>
#include <fstream>
#include <sstream>

namespace Rivet {


  class NRAD_SVJ_TRUTH : public Analysis {
  public:

    RIVET_DEFAULT_ANALYSIS_CTOR(NRAD_SVJ_TRUTH);


    void init() {
      _outName = getOption("OUT", string("nrad_truth.jsonl"));
      _minMet = getOption<double>("MINMET", 150.0);
      _minJet = getOption<double>("MINJET", 150.0);
      _out.open(_outName);
      if (!_out) throw Error("NRAD_SVJ_TRUTH: cannot open " + _outName);
      _out.precision(6);

      const FinalState fs(Cuts::abseta < 4.9);
      declare(fs, "FS");
      declare(FinalState(), "AllFS");   // every stable particle, for the invisible momentum

      // prompt leptons dressed with photons within dR < 0.1
      const FinalState photons(Cuts::abspid == PID::PHOTON);
      const PromptFinalState bareEl(Cuts::abspid == PID::ELECTRON, TauDecaysAs::PROMPT);
      const PromptFinalState bareMu(Cuts::abspid == PID::MUON, TauDecaysAs::PROMPT);
      const LeptonFinder allElecs(bareEl, photons, 0.1);
      declare(allElecs, "AllElecs");
      declare(LeptonFinder(bareEl, photons, 0.1, Cuts::pT > 5*GeV && Cuts::abseta < 2.8), "Elecs");
      declare(LeptonFinder(bareMu, photons, 0.1, Cuts::pT > 5*GeV && Cuts::abseta < 2.8), "Muons");

      // small-R jet inputs: no prompt dressed electrons; muons and invisibles removed by FastJets
      VetoedFinalState wzInputs(fs);
      wzInputs.vetoFinalState(allElecs);
      declare(wzInputs, "WZInputs");
      declare(FastJets(wzInputs, JetAlg::ANTIKT, 0.4, JetMuons::NONE, JetInvisibles::NONE), "Jets04");
      declare(FastJets(fs, JetAlg::ANTIKT, 1.0, JetMuons::NONE, JetInvisibles::NONE), "Jets10");

      declare(HeavyHadrons(Cuts::pT > 5*GeV), "HF");
      declare(TauFinder(TauDecay::HADRONIC), "HadTaus");
      declare(TauFinder(TauDecay::HADRONIC, LeptonOrigin::PROMPT), "PromptHadTaus");
    }


    void analyze(const Event& event) {
      // nominal weight and cross section, kept here because finalize() runs once per weight
      const std::valarray<double> ws = event.weights();
      const size_t iw = handler().defaultWeightIndex();
      const double w = ws.size() ? ws[std::min(iw, ws.size() - 1)] : 1.0;
      _nEvents += 1;
      _sumW += w;
      _sumW2 += w * w;
      if (w == 0) _nZeroW += 1;
      if (w < 0) { _nNegW += 1; _sumWNeg += w; }
      _nStable += apply<FinalState>(event, "AllFS").size();
      // The cross section in each event is Pythia's running estimate within its generation job. A
      // HepMC file can hold several jobs in a row: the error jumping up (or back to 0) marks the start
      // of the next job, so the last estimate of every job is kept (no split before 100 events).
      const auto xs = event.crossSections();
      if (!xs.empty()) {
        const auto& x = xs[std::min(iw, xs.size() - 1)];
        if (_segN >= 100 && _lastErr > 0 && (x.second <= 0 || x.second > 1.5 * _lastErr)) {
          _xsecJobs.push_back({_xsec, _lastErr, _segN});
          _segN = 0;
          _lastErr = 0;
        }
        _xsec = x.first;
        _xsecErr = x.second;
        if (x.second > 0) _lastErr = x.second;
        _segN += 1;
      }

      // invisible momentum: all stable particles that Rivet does not consider visible
      // ns: stable particles; nv, sv: visible ones with |eta| < 4.9 and their scalar pT sum (diagnostics)
      double nx = 0, ny = 0, dx = 0, dy = 0, nv = 0, sv = 0;
      const Particles& stable = apply<FinalState>(event, "AllFS").particles();
      for (const Particle& p : stable) {
        if (p.isVisible()) {
          if (p.abseta() < 4.9) { nv += 1; sv += p.pT(); }
          continue;
        }
        nx += p.px();
        ny += p.py();
        if (!p.isNeutrino()) {
          dx += p.px();
          dy += p.py();
        }
      }

      const Jets jets = apply<FastJets>(event, "Jets04").jetsByPt(Cuts::pT > 10*GeV);
      const double lead = jets.empty() ? 0.0 : jets[0].pT();
      // why events are skipped: kept in the summary so that empty or zero-weight records are visible
      if (nx == 0 && ny == 0) { _nNoInv += 1; if (w == 0) _nNoInvZeroW += 1; if (w < 0) _nNoInvNegW += 1; }
      if (jets.empty()) { _nNoJet += 1; if (w == 0) _nNoJetZeroW += 1; if (w < 0) _nNoJetNegW += 1; }
      if (std::hypot(nx, ny) <= _minMet || lead <= _minJet) return;
      _nWritten += 1;
      _sumWWritten += w;

      // flavour labels: each hadron goes to its nearest jet within dR < 0.3
      std::vector<int> label(jets.size(), 0);
      auto assign = [&](const Particles& hadrons, int lab) {
        for (const Particle& h : hadrons) {
          int best = -1;
          double dRbest = 0.3;
          for (size_t i = 0; i < jets.size(); ++i) {
            const double dR = deltaR(jets[i], h);
            if (dR < dRbest) { dRbest = dR; best = int(i); }
          }
          if (best >= 0 && (label[best] == 0 || (label[best] == 15 && lab != 15) || (label[best] == 4 && lab == 5)))
            label[best] = lab;
        }
      };
      const HeavyHadrons& hf = apply<HeavyHadrons>(event, "HF");
      assign(hf.bHadrons(), 5);
      assign(hf.cHadrons(), 4);
      assign(apply<TauFinder>(event, "HadTaus").taus(), 15);

      // unclustered visible momentum of the jet inputs (|eta| < 4.9, no muons, no invisibles)
      double ux = 0, uy = 0;
      for (const Particle& p : apply<VetoedFinalState>(event, "WZInputs").particles()) {
        if (!p.isVisible() || p.abspid() == PID::MUON) continue;
        ux += p.px();
        uy += p.py();
      }
      for (const Jet& j : jets) {
        ux -= j.px();
        uy -= j.py();
      }

      std::ostringstream os;
      os.precision(6);
      os << "{\"w\":" << w << ",\"ns\":" << stable.size() << ",\"nv\":" << nv << ",\"sv\":" << sv << ",\"nonint\":[" << nx << "," << ny << "],\"dark\":[" << dx << "," << dy
         << "],\"u\":[" << ux << "," << uy << "],\"tj\":[";
      for (size_t i = 0; i < jets.size(); ++i) {
        const Jet& j = jets[i];
        os << (i ? "," : "") << "[" << j.pT() << "," << j.eta() << "," << j.phi(MINUSPI_PLUSPI) << ","
           << std::max(j.mass(), 0.0) << "," << label[i] << "]";
      }
      os << "],\"tlj\":[";
      bool first = true;
      for (const Jet& j : apply<FastJets>(event, "Jets10").jetsByPt(Cuts::pT > 50*GeV && Cuts::abseta < 3.2)) {
        const fastjet::PseudoJet g = _softDrop(j.pseudojet());
        if (g.perp() < 50.0 || std::abs(g.eta()) > 3.0) continue;
        const double t1 = finite(_tau1(g)), t2 = finite(_tau2(g)), t3 = finite(_tau3(g));
        os << (first ? "" : ",") << "[" << g.perp() << "," << g.eta() << "," << mapAngleMPiToPi(g.phi()) << ","
           << std::max(g.m(), 0.0) << "," << t1 << "," << t2 << "," << t3 << "]";
        first = false;
      }
      os << "],\"el\":[";
      writeLeptons(os, apply<LeptonFinder>(event, "Elecs").dressedLeptons());
      os << "],\"mu\":[";
      writeLeptons(os, apply<LeptonFinder>(event, "Muons").dressedLeptons());
      os << "],\"tau\":[";
      first = true;
      for (const Particle& t : apply<TauFinder>(event, "PromptHadTaus").taus()) {
        FourMomentum vis;
        int nch = 0;
        for (const Particle& d : t.stableDescendants()) {
          if (!d.isVisible()) continue;
          vis += d.momentum();
          if (d.isCharged()) nch += 1;
        }
        if (vis.pT() < 5*GeV) continue;
        os << (first ? "" : ",") << "[" << vis.pT() << "," << vis.eta() << "," << vis.phi(MINUSPI_PLUSPI) << ","
           << nch << "]";
        first = false;
      }
      os << "]}\n";
      _out << os.str();
    }


    void finalize() {
      if (_summaryDone) return;   // called once per weight stream
      _summaryDone = true;
      _out.close();
      if (_segN > 0) _xsecJobs.push_back({_xsec, _xsecErr > 0 ? _xsecErr : _lastErr, _segN});
      // combination of the generation jobs weighted by their events (1/err^2 would favour low
      // estimates, since Pythia's error grows with the estimate)
      double sn = 0, snx = 0, snne = 0;
      for (const auto& j : _xsecJobs) {
        sn += j[2];
        snx += j[0] * j[2];
        snne += j[2] * j[2] * j[1] * j[1];
      }
      const double xsComb = sn > 0 ? snx / sn : 0.0;
      const double xsCombErr = sn > 0 ? std::sqrt(snne) / sn : 0.0;
      std::ostringstream jobs;
      jobs.precision(10);
      for (size_t i = 0; i < _xsecJobs.size(); ++i)
        jobs << (i ? "," : "") << "[" << finite(_xsecJobs[i][0]) << "," << finite(_xsecJobs[i][1]) << ","
             << _xsecJobs[i][2] << "]";
      std::ofstream s(_outName + ".summary.json");
      s.precision(10);
      s << "{\"n_events\":" << _nEvents << ",\"sum_w\":" << _sumW << ",\"sum_w2\":" << _sumW2
        << ",\"n_written\":" << _nWritten << ",\"sum_w_written\":" << _sumWWritten
        << ",\"xsec_pb\":" << finite(xsComb) << ",\"xsec_err_pb\":" << finite(xsCombErr)
        << ",\"xsec_last_pb\":" << finite(_xsec) << ",\"xsec_jobs\":[" << jobs.str() << "]"
        << ",\"n_zero_w\":" << _nZeroW << ",\"n_neg_w\":" << _nNegW << ",\"sum_w_neg\":" << _sumWNeg
        << ",\"n_no_invisible\":" << _nNoInv << ",\"n_no_invisible_zero_w\":" << _nNoInvZeroW
        << ",\"n_no_invisible_neg_w\":" << _nNoInvNegW
        << ",\"n_no_jet\":" << _nNoJet << ",\"n_no_jet_zero_w\":" << _nNoJetZeroW << ",\"n_no_jet_neg_w\":" << _nNoJetNegW
        << ",\"mean_n_stable\":" << (_nEvents > 0 ? _nStable / _nEvents : 0.0)
        << ",\"min_met\":" << _minMet << ",\"min_jet\":" << _minJet << ",\"rivet_analysis\":\"NRAD_SVJ_TRUTH\"}\n";
    }


  private:

    static double finite(double x) { return std::isfinite(x) ? x : -1.0; }

    static void writeLeptons(std::ostringstream& os, const DressedLeptons& leps) {
      bool first = true;
      for (const DressedLepton& l : leps) {
        os << (first ? "" : ",") << "[" << l.pT() << "," << l.eta() << "," << l.phi(MINUSPI_PLUSPI) << ","
           << l.charge() << "]";
        first = false;
      }
    }

    std::string _outName;
    double _minMet = 150.0, _minJet = 150.0;
    std::ofstream _out;
    bool _summaryDone = false;
    double _nEvents = 0, _sumW = 0, _sumW2 = 0, _nWritten = 0, _sumWWritten = 0;
    double _xsec = 0, _xsecErr = 0, _lastErr = 0, _segN = 0;
    std::vector<std::array<double, 3>> _xsecJobs;   // per generation job: cross section, error, events
    double _nZeroW = 0, _nNegW = 0, _sumWNeg = 0, _nNoInv = 0, _nNoInvZeroW = 0, _nNoJet = 0, _nNoJetZeroW = 0, _nStable = 0;
    double _nNoInvNegW = 0, _nNoJetNegW = 0;

    fastjet::contrib::SoftDrop _softDrop{1.0, 0.1, 1.0};
    fastjet::contrib::Nsubjettiness _tau1{1, fastjet::contrib::WTA_KT_Axes(), fastjet::contrib::NormalizedMeasure(1.0, 1.0)};
    fastjet::contrib::Nsubjettiness _tau2{2, fastjet::contrib::WTA_KT_Axes(), fastjet::contrib::NormalizedMeasure(1.0, 1.0)};
    fastjet::contrib::Nsubjettiness _tau3{3, fastjet::contrib::WTA_KT_Axes(), fastjet::contrib::NormalizedMeasure(1.0, 1.0)};

  };


  RIVET_DECLARE_PLUGIN(NRAD_SVJ_TRUTH);

}
