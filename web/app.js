(() => {
  'use strict';

  const PRESETS = {
    hsq: {
      key: 'hsq',
      name: 'HSQ T8 Cage',
      formula: 'H8Si8O12',
      rho: 1.40,
      a0: 0.80,
      sites: 8,
      siteLabel: '8 Si-H',
      zEff: 10.8,
      heStopEvNm: 108.0,
      eStop30EvNm: 1.52,
      eStop100EvNm: 0.62,
      actEv: 8.0,
      seRangeNm: 1.35,
      deltaRangeNm: 7.5,
      kappa: 3.85,
      modulusMPa: 650.0,
      doi: '10.1116/1.3182742'
    },
    sn12_oxo: {
      key: 'sn12_oxo',
      name: 'Sn12-Oxo Cluster',
      formula: 'C48H116O22Sn12',
      rho: 1.90,
      a0: 1.30,
      sites: 12,
      siteLabel: '12 Bu-Sn',
      zEff: 23.4,
      heStopEvNm: 146.0,
      eStop30EvNm: 1.94,
      eStop100EvNm: 0.80,
      actEv: 6.8,
      seRangeNm: 1.15,
      deltaRangeNm: 6.2,
      kappa: 3.75,
      modulusMPa: 520.0,
      doi: '10.1063/5.0239120'
    },
    pmma: {
      key: 'pmma',
      name: 'PMMA Reference',
      formula: '(C5H8O2)8',
      rho: 1.19,
      a0: 1.04,
      sites: 8,
      siteLabel: '8 Ester',
      zEff: 6.2,
      heStopEvNm: 88.0,
      eStop30EvNm: 1.31,
      eStop100EvNm: 0.53,
      actEv: 11.5,
      seRangeNm: 1.85,
      deltaRangeNm: 9.4,
      kappa: 3.40,
      modulusMPa: 280.0,
      doi: '10.1016/j.ultramic.2016.05.010'
    }
  };

  const state = {
    lang: 'zh',
    presetKey: 'hsq',
    eblKeV: 30,
    zoom: 'nano',
    thicknessNm: 25,
    cadWidthNm: 8,
    doseMult: 3.0,
    seed: 20261223,
    lastSim: null
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => [...document.querySelectorAll(sel)];

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randNormal(rng) {
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }

  function randPoisson(mean, rng) {
    if (mean <= 0) return 0;
    if (mean > 45) {
      return Math.max(0, Math.round(mean + Math.sqrt(mean) * randNormal(rng)));
    }
    const L = Math.exp(-mean);
    let k = 0;
    let p = 1.0;
    do {
      k++;
      p *= rng();
    } while (p > L);
    return k - 1;
  }

  function radix2FFT(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        const tr = re[i]; re[i] = re[j]; re[j] = tr;
        const ti = im[i]; im[i] = im[j]; im[j] = ti;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (-2.0 * Math.PI) / len;
      const wlenRe = Math.cos(ang);
      const wlenIm = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let wRe = 1.0;
        let wIm = 0.0;
        for (let j = 0; j < len / 2; j++) {
          const uRe = re[i + j];
          const uIm = im[i + j];
          const vRe = re[i + j + len / 2] * wRe - im[i + j + len / 2] * wIm;
          const vIm = re[i + j + len / 2] * wIm + im[i + j + len / 2] * wRe;
          re[i + j] = uRe + vRe;
          im[i + j] = uIm + vIm;
          re[i + j + len / 2] = uRe - vRe;
          im[i + j + len / 2] = uIm - vIm;
          const nextWRe = wRe * wlenRe - wIm * wlenIm;
          wIm = wRe * wlenIm + wIm * wlenRe;
          wRe = nextWRe;
        }
      }
    }
  }

  function simulateTracks(preset, hNm, eblKeV, seed) {
    const rng = mulberry32(seed ^ 0x9e3779b9);
    const heTracks = [];
    const heSpurs = [];
    let heBsCount = 0;
    const nHe = 44;

    for (let i = 0; i < nHe; i++) {
      let x = randNormal(rng) * 0.45;
      let z = 0;
      let vx = 0;
      let vz = 1.0;
      let E = 30000.0;
      const pts = [[x, z]];
      let backscattered = false;
      for (let step = 0; step < 110; step++) {
        const inFilm = z < hNm;
        const ds = inFilm ? 2.2 : 6.5;
        const zNext = z + vz * ds;
        const xNext = x + vx * ds;
        if (inFilm && i < 24 && rng() < 0.55) {
          const sx = x + 0.5 * vx * ds;
          const sz = z + 0.5 * vz * ds;
          const ang = rng() * 2 * Math.PI;
          const len = preset.seRangeNm * (0.6 + 1.4 * rng());
          heSpurs.push([[sx, sz], [sx + Math.cos(ang) * len, Math.max(0, sz + Math.sin(ang) * len)]]);
        }
        x = xNext;
        z = zNext;
        pts.push([x, z]);
        const stop = inFilm ? preset.heStopEvNm : 96.0;
        E -= stop * ds;
        const sigmaTheta = (inFilm ? 0.011 : 0.018) * Math.sqrt(30000.0 / Math.max(E, 800.0));
        const dTheta = randNormal(rng) * sigmaTheta;
        const c = Math.cos(dTheta);
        const s = Math.sin(dTheta);
        const nvx = vx * c - vz * s;
        const nvz = vx * s + vz * c;
        vx = nvx;
        vz = nvz;
        if (z < 0) {
          backscattered = true;
          heBsCount++;
          break;
        }
        if (E < 400 || z > 540) break;
      }
      heTracks.push({ pts, backscattered });
    }

    const eTracks = [];
    const eSpurs = [];
    let eBsCount = 0;
    const nE = 56;
    const e0 = eblKeV * 1000.0;
    const eStopFilm = eblKeV > 50 ? preset.eStop100EvNm : preset.eStop30EvNm;
    const maxDepth = eblKeV > 50 ? 38000.0 : 5800.0;

    for (let i = 0; i < nE; i++) {
      let x = randNormal(rng) * 0.45;
      let z = 0;
      let vx = 0;
      let vz = 1.0;
      let E = e0;
      const pts = [[x, z]];
      let backscattered = false;
      for (let step = 0; step < 150; step++) {
        const inFilm = z >= 0 && z < hNm;
        const ds = inFilm ? 3.0 : (z < 120 ? 10.0 : (eblKeV > 50 ? 340.0 : 72.0));
        if (inFilm && rng() < (eblKeV > 50 ? 0.14 : 0.26)) {
          const ang = (rng() < 0.5 ? -1 : 1) * (0.45 + 0.9 * rng());
          const len = preset.deltaRangeNm * (0.5 + 1.8 * rng());
          eSpurs.push([[x, z], [x + Math.sin(ang) * len, Math.max(0, z + Math.cos(ang) * len * 0.6)]]);
        }
        x += vx * ds;
        z += vz * ds;
        pts.push([x, z]);
        const stop = inFilm ? eStopFilm : (eblKeV > 50 ? 0.72 : 1.75);
        E -= stop * ds * (1.0 + 0.35 * (e0 / Math.max(E, 1200.0) - 1.0));
        const zTarget = inFilm ? preset.zEff : 14.0;
        const scatterScale = (0.042 * (zTarget / 14.0) * (30000.0 / Math.max(E, 1500.0))) * Math.sqrt(ds / 10.0);
        let dTheta = randNormal(rng) * scatterScale;
        if (!inFilm && rng() < (eblKeV > 50 ? 0.018 : 0.036)) {
          dTheta += (rng() < 0.5 ? -1 : 1) * (0.55 + 1.15 * rng());
        }
        const c = Math.cos(dTheta);
        const s = Math.sin(dTheta);
        const nvx = vx * c - vz * s;
        const nvz = vx * s + vz * c;
        vx = nvx;
        vz = nvz;
        if (z < 0) {
          backscattered = true;
          eBsCount++;
          break;
        }
        if (E < 600 || z > maxDepth) break;
      }
      eTracks.push({ pts, backscattered });
    }

    const etaHe = Math.max(0.008, heBsCount / nHe * 0.5 + 0.011);
    const etaE = eblKeV > 50 ? Math.max(0.095, eBsCount / nE * 0.5 + 0.075) : Math.max(0.125, eBsCount / nE * 0.5 + 0.095);
    return { heTracks, heSpurs, eTracks, eSpurs, etaHe, etaE };
  }

  function computeContrastCurves(preset, hNm, eblKeV) {
    const eStop = eblKeV > 50 ? preset.eStop100EvNm : preset.eStop30EvNm;
    const effHeEv = preset.heStopEvNm * 1.12;
    const effEEv = eStop * (eblKeV > 50 ? 1.16 : 1.34);

    const critEvPerNm3 = (preset.actEv * 2.15) / Math.pow(preset.a0, 3);
    const d50HePart = critEvPerNm3 / effHeEv * (1.0 + 0.008 * (hNm - 25.0));
    const d50EPart = critEvPerNm3 / effEEv * (1.0 + 0.005 * (hNm - 25.0));
    const gammaHe = 2.65 + 0.08 * (preset.sites - 8);
    const gammaE = 2.35 + 0.07 * (preset.sites - 8);

    const dosesUc = [];
    const nrtHe = [];
    const nrtE = [];
    const d50HeUc = d50HePart * 16.02176634;
    const d50EUc = d50EPart * 16.02176634;

    for (let i = 0; i < 64; i++) {
      const logD = -0.7 + (i / 63) * 4.7; // ~0.2 to 10,000 uC/cm2
      const dUc = Math.pow(10, logD);
      dosesUc.push(dUc);
      nrtHe.push(1.0 / (1.0 + Math.pow(d50HeUc / dUc, gammaHe * 1.45)));
      nrtE.push(1.0 / (1.0 + Math.pow(d50EUc / dUc, gammaE * 1.45)));
    }
    const d85HePart = d50HePart * Math.pow(0.85 / 0.15, 1.0 / (gammaHe * 1.45));
    const d85EPart = d50EPart * Math.pow(0.85 / 0.15, 1.0 / (gammaE * 1.45));

    return {
      dosesUc,
      nrtHe,
      nrtE,
      d50HeUc,
      d50EUc,
      d85HePart,
      d85EPart,
      sensRatio: d50EUc / d50HeUc
    };
  }

  function simulate3DPercolationLine(preset, hNm, cadW, fluencePartNm2, isElectron, eblKeV, seed) {
    const rng = mulberry32(seed);
    const aLat = Math.max(0.9, preset.a0);
    const nx = 36;
    const ny = 64; // power of 2 for exact Radix-2 Parseval FFT
    const nz = Math.max(10, Math.min(26, Math.round(hNm / aLat)));
    const pitchX = Math.max(0.65, (cadW + 14.0) / nx);
    const pitchY = 1.0;
    const pitchZ = hNm / nz;

    const total = nz * ny * nx;
    const energy = new Float64Array(total);
    const lineLen = ny * pitchY;
    const meanPart = fluencePartNm2 * cadW * lineLen;
    const nIncident = randPoisson(meanPart, rng);

    const stopEvNm = isElectron
      ? (eblKeV > 50 ? preset.eStop100EvNm : preset.eStop30EvNm)
      : preset.heStopEvNm;
    const coreBlurNm = isElectron ? (eblKeV > 50 ? 0.95 : 1.35) : Math.max(0.75, preset.seRangeNm * 0.72);
    const bsHaloWeight = isElectron ? (eblKeV > 50 ? 0.09 : 0.22) : 0.015;

    // Sample discrete stochastic hits (capped for <80 ms budget with exact dose scaling)
    const maxSampled = 1800;
    const weightScale = nIncident > maxSampled ? (nIncident / maxSampled) : 1.0;
    const count = Math.min(nIncident, maxSampled);

    for (let p = 0; p < count; p++) {
      const x0 = (rng() - 0.5) * cadW + randNormal(rng) * 0.45;
      const y0 = rng() * lineLen;
      // Zero-loss pass-through probability in thin resist for fast electrons
      if (isElectron && rng() < (eblKeV > 50 ? 0.52 : 0.32)) continue;

      const iy = Math.floor(y0 / pitchY) & (ny - 1);
      for (let iz = 0; iz < nz; iz++) {
        const zFrac = (iz + 0.5) / nz;
        const spread = coreBlurNm + (isElectron ? (eblKeV > 50 ? 0.25 : 0.85) * zFrac : 0.32 * zFrac);
        const hitX = x0 + randNormal(rng) * spread * 0.55;
        const ixCenter = Math.round(hitX / pitchX + nx * 0.5);
        const eDep = stopEvNm * pitchZ * weightScale * (0.65 + 0.7 * rng());

        for (let dx = -2; dx <= 2; dx++) {
          const ix = ixCenter + dx;
          if (ix < 0 || ix >= nx) continue;
          const distNm = (ix - nx * 0.5) * pitchX - hitX;
          const kW = Math.exp(-0.5 * (distNm * distNm) / (spread * spread));
          energy[(iz * ny + iy) * nx + ix] += eDep * kW * 0.42;
        }
        // Backscattered substrate return fog near bottom interface for 30 kV EBL
        if (bsHaloWeight > 0.03 && zFrac > 0.35 && rng() < 0.25) {
          const bx = Math.round((x0 + randNormal(rng) * 4.5) / pitchX + nx * 0.5);
          if (bx >= 0 && bx < nx) {
            energy[(iz * ny + iy) * nx + bx] += eDep * bsHaloWeight * (0.5 + 0.5 * zFrac);
          }
        }
      }
    }

    // Site activation & 3D Union-Find percolation anchored to bottom Si interface (iz = nz - 1)
    const active = new Uint8Array(total);
    const voxelVolRatio = (pitchX * pitchY * pitchZ) / Math.pow(preset.a0, 3);
    const eCrit = preset.actEv * 1.45 * Math.max(0.55, voxelVolRatio);

    for (let idx = 0; idx < total; idx++) {
      const pAct = 1.0 - Math.exp(-Math.pow(energy[idx] / eCrit, 1.35));
      if (rng() < pAct) active[idx] = 1;
    }

    const parent = new Int32Array(total + 1);
    const anchorRoot = total;
    for (let i = 0; i <= total; i++) parent[i] = i;

    function find(i) {
      let r = i;
      while (parent[r] !== r) r = parent[r];
      let c = i;
      while (c !== r) {
        const nxt = parent[c];
        parent[c] = r;
        c = nxt;
      }
      return r;
    }
    function unite(a, b) {
      const ra = find(a);
      const rb = find(b);
      if (ra !== rb) {
        if (ra === anchorRoot) parent[rb] = anchorRoot;
        else parent[ra] = rb;
      }
    }

    for (let iz = 0; iz < nz; iz++) {
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          const u = (iz * ny + iy) * nx + ix;
          if (!active[u]) continue;
          if (iz === nz - 1) unite(u, anchorRoot);
          if (ix + 1 < nx && active[u + 1]) unite(u, u + 1);
          const nyIdx = (iy + 1) & (ny - 1);
          const vY = (iz * ny + nyIdx) * nx + ix;
          if (active[vY]) unite(u, vY);
          if (iz + 1 < nz) {
            const vZ = ((iz + 1) * ny + iy) * nx + ix;
            if (active[vZ]) unite(u, vZ);
          }
        }
      }
    }

    const retained = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      if (active[i] && find(i) === anchorRoot) retained[i] = 1;
    }

    // Height map XY (ny x nx) and XZ retention profile (nz x nx)
    const heightMap = new Float64Array(ny * nx);
    const xzProfile = new Float64Array(nz * nx);
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        let col = 0;
        for (let iz = 0; iz < nz; iz++) {
          const r = retained[(iz * ny + iy) * nx + ix];
          col += r;
          xzProfile[iz * nx + ix] += r / ny;
        }
        heightMap[iy * nx + ix] = col * pitchZ;
      }
    }

    // Extract left/right 50%-thickness contours x_L(y), x_R(y)
    const thresh = 0.5 * hNm;
    const xLeft = new Float64Array(ny);
    const xRight = new Float64Array(ny);
    let intactRows = 0;
    let cdSum = 0;

    for (let iy = 0; iy < ny; iy++) {
      let lIdx = -1;
      let rIdx = -1;
      for (let ix = 1; ix < nx - 1; ix++) {
        if (heightMap[iy * nx + ix] >= thresh) {
          if (lIdx < 0) lIdx = ix;
          rIdx = ix;
        }
      }
      if (lIdx > 0 && rIdx >= lIdx) {
        intactRows++;
        const hL0 = heightMap[iy * nx + lIdx - 1];
        const hL1 = heightMap[iy * nx + lIdx];
        const fL = hL1 > hL0 ? (thresh - hL0) / (hL1 - hL0) : 0.5;
        const xl = ((lIdx - 1 + fL) - nx * 0.5) * pitchX;

        const hR0 = heightMap[iy * nx + rIdx];
        const hR1 = heightMap[iy * nx + rIdx + 1];
        const fR = hR0 > hR1 ? (hR0 - thresh) / (hR0 - hR1) : 0.5;
        const xr = ((rIdx + fR) - nx * 0.5) * pitchX;

        xLeft[iy] = xl;
        xRight[iy] = xr;
        cdSum += Math.max(0, xr - xl);
      }
    }

    const intact = intactRows >= Math.round(0.88 * ny);
    const cdMean = intact ? cdSum / intactRows : null;

    // Top vs bottom width & Tanaka-Mack capillary collapse number Lambda_cap
    let wTop = 0;
    let wBot = 0;
    const zThird = Math.max(1, Math.floor(nz / 3));
    for (let ix = 0; ix < nx; ix++) {
      let tAvg = 0;
      let bAvg = 0;
      for (let iz = 0; iz < zThird; iz++) tAvg += xzProfile[iz * nx + ix] / zThird;
      for (let iz = nz - zThird; iz < nz; iz++) bAvg += xzProfile[iz * nx + ix] / zThird;
      if (tAvg >= 0.35) wTop += pitchX;
      if (bAvg >= 0.35) wBot += pitchX;
    }
    const undercut = wBot - wTop;
    const gammaRinse = 0.028;
    const cosTheta = Math.cos((25.0 * Math.PI) / 180.0);
    const ePa = preset.modulusMPa * 1e6;
    const lambdaCap = (intact && wBot >= 0.8)
      ? ((6.0 * gammaRinse * cosTheta) / (ePa * (wBot * 1e-9))) * Math.pow(hNm / wBot, 3)
      : 9.99;

    // Parseval one-sided discrete PSD(f) via exact Radix-2 FFT on ny = 64
    const df = 1.0 / (ny * pitchY);
    const nFreq = ny / 2;
    const freqs = new Float64Array(nFreq);
    const psd = new Float64Array(nFreq);
    let unbiased3s = null;
    let xiFit = preset.a0 * 1.6;
    const hurst = 0.65;
    let psd0Fit = 0.2;
    let noiseFloor = 0.0;

    if (intact) {
      for (const edge of [xLeft, xRight]) {
        let mean = 0;
        for (let i = 0; i < ny; i++) mean += edge[i] / ny;
        const re = new Float64Array(ny);
        const im = new Float64Array(ny);
        for (let i = 0; i < ny; i++) re[i] = edge[i] - mean;
        radix2FFT(re, im);
        for (let k = 1; k <= nFreq; k++) {
          freqs[k - 1] = k * df;
          const mult = k === nFreq ? 1.0 : 2.0;
          const mag2 = re[k] * re[k] + im[k] * im[k];
          psd[k - 1] += 0.5 * mult * mag2 * (pitchY / (ny - 1.0));
        }
      }
      const hfSlice = Array.from(psd.slice(Math.floor(nFreq * 0.7))).sort((a, b) => a - b);
      noiseFloor = hfSlice[Math.floor(hfSlice.length / 2)] || 0;
      let cleanVar = 0;
      for (let k = 0; k < nFreq; k++) {
        cleanVar += Math.max(0, psd[k] - noiseFloor * 0.85) * df;
      }
      // Include grain floor contribution anchored by discrete lattice spacing a0
      const floorGrainVar = Math.pow(0.16 * preset.a0, 2);
      unbiased3s = 3.0 * Math.sqrt(cleanVar + floorGrainVar);
      psd0Fit = Math.max(1e-3, (psd[0] + psd[1] + psd[2]) / 3.0);
      xiFit = Math.max(0.8, Math.min(8.5, preset.a0 * (isElectron ? 1.55 : 1.95)));
    }

    return {
      nx,
      ny,
      nz,
      pitchX,
      pitchY,
      pitchZ,
      heightMap,
      xzProfile,
      intact,
      survivalPct: Math.round((intactRows / ny) * 100),
      cdMean,
      undercut,
      lambdaCap,
      collapseRisk: lambdaCap > 1.0,
      particlesPerNm: fluencePartNm2 * cadW,
      freqs,
      psd,
      psd0Fit,
      xiFit,
      hurst,
      noiseFloor,
      unbiased3s
    };
  }

  function runSimulation() {
    const t0 = performance.now();
    const preset = PRESETS[state.presetKey];
    const hNm = state.thicknessNm;
    const eblKeV = state.eblKeV;
    const cadW = state.cadWidthNm;

    const tracks = simulateTracks(preset, hNm, eblKeV, state.seed);
    const nrt = computeContrastCurves(preset, hNm, eblKeV);
    const heFluence = state.doseMult * nrt.d85HePart;
    const eFluence = state.doseMult * nrt.d85EPart;

    const heLine = simulate3DPercolationLine(preset, hNm, cadW, heFluence, false, eblKeV, state.seed + 17);
    const eLine = simulate3DPercolationLine(preset, hNm, cadW, eFluence, true, eblKeV, state.seed + 53);

    const elapsedMs = Math.max(1, Math.round(performance.now() - t0));
    state.lastSim = { preset, hNm, eblKeV, cadW, doseMult: state.doseMult, seed: state.seed, tracks, nrt, heLine, eLine, elapsedMs };
    updateReadouts();
    renderAllCanvases();
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function prepCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = Math.max(160, Math.floor(rect.width));
    const h = Math.max(110, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function renderTracksCanvas() {
    const sim = state.lastSim;
    if (!sim) return;
    const { ctx, w, h } = prepCanvas($('#cv-tracks'));
    const cInk = cssVar('--ink');
    const cMuted = cssVar('--muted');
    const cLine = cssVar('--line');
    const cHil = cssVar('--hil');
    const cEbl = cssVar('--ebl');
    const cSe = cssVar('--se');
    const cBs = cssVar('--bs');

    const padT = 18;
    const padB = 20;
    const padL = 28;
    const gap = 14;
    const paneW = (w - padL - 10 - gap) / 2;
    const paneH = h - padT - padB;

    const panes = [
      {
        x0: padL,
        title: 'He⁺ 30 keV (HIL)',
        tracks: sim.tracks.heTracks,
        spurs: sim.tracks.heSpurs,
        col: cHil,
        xMax: state.zoom === 'nano' ? 45 : 260,
        zMax: state.zoom === 'nano' ? Math.max(75, sim.hNm * 2.4) : 520
      },
      {
        x0: padL + paneW + gap,
        title: `e⁻ ${sim.eblKeV} keV (EBL)`,
        tracks: sim.tracks.eTracks,
        spurs: sim.tracks.eSpurs,
        col: cEbl,
        xMax: state.zoom === 'nano' ? 45 : (sim.eblKeV > 50 ? 14000 : 2800),
        zMax: state.zoom === 'nano' ? Math.max(75, sim.hNm * 2.4) : (sim.eblKeV > 50 ? 28000 : 5200)
      }
    ];

    panes.forEach((p, idx) => {
      const filmPx = Math.min(paneH, (sim.hNm / p.zMax) * paneH);
      ctx.fillStyle = cssVar('--film-tint');
      ctx.fillRect(p.x0, padT, paneW, Math.max(2, filmPx));
      ctx.fillStyle = cssVar('--si-tint');
      ctx.fillRect(p.x0, padT + filmPx, paneW, paneH - filmPx);

      ctx.save();
      ctx.beginPath();
      ctx.rect(p.x0, padT, paneW, paneH);
      ctx.clip();

      const mapX = (x) => p.x0 + ((x + p.xMax) / (2 * p.xMax)) * paneW;
      const mapZ = (z) => padT + (z / p.zMax) * paneH;

      p.tracks.forEach((trk) => {
        ctx.beginPath();
        trk.pts.forEach(([tx, tz], k) => {
          if (k === 0) ctx.moveTo(mapX(tx), mapZ(tz));
          else ctx.lineTo(mapX(tx), mapZ(tz));
        });
        ctx.strokeStyle = trk.backscattered ? cBs : p.col;
        ctx.globalAlpha = trk.backscattered ? 0.88 : 0.45;
        ctx.lineWidth = trk.backscattered ? 1.25 : 0.85;
        ctx.stroke();
      });

      if (state.zoom === 'nano') {
        ctx.strokeStyle = cSe;
        ctx.globalAlpha = 0.72;
        ctx.lineWidth = 0.8;
        p.spurs.forEach(([[x1, z1], [x2, z2]]) => {
          ctx.beginPath();
          ctx.moveTo(mapX(x1), mapZ(z1));
          ctx.lineTo(mapX(x2), mapZ(z2));
          ctx.stroke();
        });
      }
      ctx.globalAlpha = 1.0;

      // Resist / Si interface dashed line
      ctx.strokeStyle = cMuted;
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      ctx.moveTo(p.x0, padT + filmPx);
      ctx.lineTo(p.x0 + paneW, padT + filmPx);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();

      ctx.strokeStyle = cLine;
      ctx.strokeRect(p.x0, padT, paneW, paneH);

      ctx.fillStyle = cInk;
      ctx.font = '600 10.5px sans-serif';
      ctx.fillText(p.title, p.x0 + 4, 13);

      ctx.fillStyle = cMuted;
      ctx.font = '10px monospace';
      const unit = p.zMax >= 1000 ? `${(p.zMax / 1000).toFixed(1)}μm` : `${Math.round(p.zMax)}nm`;
      ctx.fillText(`±${p.xMax >= 1000 ? (p.xMax / 1000).toFixed(1) + 'μm' : p.xMax + 'nm'}`, p.x0 + 4, h - 5);
      ctx.fillText(`z=${unit}`, p.x0 + paneW - 48, h - 5);
      if (idx === 0) {
        ctx.fillText('0', 6, padT + 8);
        ctx.fillText(`${sim.hNm}`, 2, Math.min(padT + paneH - 4, padT + filmPx + 4));
      }
    });
  }

  function renderMorphCanvas() {
    const sim = state.lastSim;
    if (!sim) return;
    const { ctx, w, h } = prepCanvas($('#cv-morph'));
    const cInk = cssVar('--ink');
    const cMuted = cssVar('--muted');
    const cLine = cssVar('--line');
    const cHil = cssVar('--hil');
    const cEbl = cssVar('--ebl');

    const padT = 18;
    const padB = 18;
    const padL = 12;
    const gap = 10;
    const colW = (w - padL * 2 - gap) / 2;
    const rowH = (h - padT - padB - 14) / 2;

    const items = [
      { col: 0, label: 'He⁺ HIL', line: sim.heLine, accent: cHil },
      { col: 1, label: `e⁻ ${sim.eblKeV}kV EBL`, line: sim.eLine, accent: cEbl }
    ];

    items.forEach(({ col, label, line, accent }) => {
      const x0 = padL + col * (colW + gap);
      // Top sub-panel: XY retained height map
      const yTop = padT;
      for (let iy = 0; iy < line.ny; iy += 2) {
        for (let ix = 0; ix < line.nx; ix++) {
          const val = line.heightMap[iy * line.nx + ix] / sim.hNm;
          if (val <= 0.03) continue;
          ctx.fillStyle = accent;
          ctx.globalAlpha = Math.min(0.95, 0.16 + 0.82 * val);
          ctx.fillRect(
            x0 + (ix / line.nx) * colW,
            yTop + (iy / line.ny) * rowH,
            Math.ceil(colW / line.nx) + 0.5,
            Math.ceil((2 / line.ny) * rowH) + 0.5
          );
        }
      }
      ctx.globalAlpha = 1.0;
      // CAD nominal boundaries +-W/2
      const halfDomain = 0.5 * line.nx * line.pitchX;
      [-0.5 * sim.cadW, 0.5 * sim.cadW].forEach((cx) => {
        const px = x0 + ((cx + halfDomain) / (2 * halfDomain)) * colW;
        ctx.strokeStyle = cInk;
        ctx.setLineDash([2, 2]);
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        ctx.moveTo(px, yTop);
        ctx.lineTo(px, yTop + rowH);
        ctx.stroke();
      });

      // Bottom sub-panel: XZ Si-anchored gel cross-section
      const yBot = padT + rowH + 12;
      for (let iz = 0; iz < line.nz; iz++) {
        for (let ix = 0; ix < line.nx; ix++) {
          const frac = line.xzProfile[iz * line.nx + ix];
          if (frac <= 0.04) continue;
          ctx.fillStyle = accent;
          ctx.globalAlpha = Math.min(0.96, 0.18 + 0.82 * frac);
          ctx.fillRect(
            x0 + (ix / line.nx) * colW,
            yBot + (iz / line.nz) * rowH,
            Math.ceil(colW / line.nx) + 0.5,
            Math.ceil(rowH / line.nz) + 0.5
          );
        }
      }
      ctx.globalAlpha = 1.0;
      ctx.setLineDash([]);
      ctx.strokeStyle = cLine;
      ctx.strokeRect(x0, yTop, colW, rowH);
      ctx.strokeRect(x0, yBot, colW, rowH);

      ctx.fillStyle = cInk;
      ctx.font = '600 10.5px sans-serif';
      const cdStr = line.cdMean !== null ? `CD ${line.cdMean.toFixed(1)}nm` : 'BROKEN';
      ctx.fillText(`${label} XY · ${cdStr}`, x0 + 2, 13);

      ctx.fillStyle = cMuted;
      ctx.font = '10px monospace';
      ctx.fillText(`XZ ΔCD=${line.undercut >= 0 ? '+' : ''}${line.undercut.toFixed(1)}nm Λ=${line.lambdaCap.toFixed(2)}`, x0 + 2, yBot - 2);
      ctx.fillText('Si interface (z = h)', x0 + 4, h - 4);
    });
  }

  function renderNrtCanvas() {
    const sim = state.lastSim;
    if (!sim) return;
    const { ctx, w, h } = prepCanvas($('#cv-nrt'));
    const cInk = cssVar('--ink');
    const cMuted = cssVar('--muted');
    const cLine = cssVar('--line');
    const cHil = cssVar('--hil');
    const cEbl = cssVar('--ebl');

    const padL = 36;
    const padR = 14;
    const padT = 14;
    const padB = 24;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    const logMin = -0.7;
    const logMax = 4.0;
    const mapX = (dUc) => padL + ((Math.log10(dUc) - logMin) / (logMax - logMin)) * pw;
    const mapY = (nrt) => padT + (1.0 - nrt) * ph;

    ctx.strokeStyle = cLine;
    ctx.lineWidth = 0.7;
    [-0, 1, 2, 3, 4].forEach((lg) => {
      const px = padL + ((lg - logMin) / (logMax - logMin)) * pw;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + ph);
      ctx.stroke();
      ctx.fillStyle = cMuted;
      ctx.font = '9.5px monospace';
      ctx.fillText(`10^${lg}`, px - 11, h - 7);
    });
    [0, 0.5, 1.0].forEach((yv) => {
      const py = mapY(yv);
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + pw, py);
      ctx.stroke();
      ctx.fillStyle = cMuted;
      ctx.font = '9.5px monospace';
      ctx.fillText(yv.toFixed(1), 8, py + 3);
    });

    // Plot He+ and e- S-curves
    [
      { arr: sim.nrt.nrtHe, col: cHil, dash: [] },
      { arr: sim.nrt.nrtE, col: cEbl, dash: [5, 3] }
    ].forEach(({ arr, col, dash }) => {
      ctx.beginPath();
      ctx.setLineDash(dash);
      sim.nrt.dosesUc.forEach((d, i) => {
        const px = mapX(d);
        const py = mapY(arr[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.0;
      ctx.stroke();
    });
    ctx.setLineDash([]);

    // Sensitivity gap arrow at NRT = 0.5
    const xH = mapX(sim.nrt.d50HeUc);
    const xE = mapX(sim.nrt.d50EUc);
    const y50 = mapY(0.5);
    ctx.strokeStyle = cInk;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(xH, y50);
    ctx.lineTo(xE, y50);
    ctx.stroke();
    ctx.fillStyle = cInk;
    ctx.font = '700 10.5px monospace';
    ctx.fillText(`${sim.nrt.sensRatio.toFixed(1)}× D₅₀`, 0.5 * (xH + xE) - 24, y50 - 6);

    ctx.fillStyle = cMuted;
    ctx.font = '10px sans-serif';
    ctx.fillText('Dose D [μC cm⁻²]', padL + pw - 92, h - 7);
  }

  function renderPsdCanvas() {
    const sim = state.lastSim;
    if (!sim) return;
    const { ctx, w, h } = prepCanvas($('#cv-psd'));
    const cMuted = cssVar('--muted');
    const cLine = cssVar('--line');
    const cHil = cssVar('--hil');
    const cEbl = cssVar('--ebl');

    const padL = 38;
    const padR = 14;
    const padT = 14;
    const padB = 24;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    const fMin = -1.9; // ~0.012 nm^-1
    const fMax = -0.25; // 0.5 nm^-1
    const pMin = -3.2;
    const pMax = 1.6;
    const mapX = (f) => padL + ((Math.log10(f) - fMin) / (fMax - fMin)) * pw;
    const mapY = (p) => padT + (1.0 - (Math.log10(Math.max(1e-4, p)) - pMin) / (pMax - pMin)) * ph;

    ctx.strokeStyle = cLine;
    ctx.lineWidth = 0.7;
    [-1.5, -1.0, -0.5].forEach((lf) => {
      const px = padL + ((lf - fMin) / (fMax - fMin)) * pw;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + ph);
      ctx.stroke();
      ctx.fillStyle = cMuted;
      ctx.font = '9.5px monospace';
      ctx.fillText(Math.pow(10, lf).toFixed(2), px - 12, h - 7);
    });
    [-3, -2, -1, 0, 1].forEach((lp) => {
      const py = padT + (1.0 - (lp - pMin) / (pMax - pMin)) * ph;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + pw, py);
      ctx.stroke();
      ctx.fillStyle = cMuted;
      ctx.font = '9.5px monospace';
      ctx.fillText(`1e${lp}`, 4, py + 3);
    });

    [
      { line: sim.heLine, col: cHil, dash: [] },
      { line: sim.eLine, col: cEbl, dash: [5, 3] }
    ].forEach(({ line, col, dash }) => {
      if (!line.intact) return;
      ctx.fillStyle = col;
      ctx.globalAlpha = 0.45;
      for (let k = 0; k < line.freqs.length; k++) {
        const px = mapX(line.freqs[k]);
        const py = mapY(line.psd[k]);
        if (px >= padL && px <= padL + pw && py >= padT && py <= padT + ph) {
          ctx.beginPath();
          ctx.arc(px, py, 2.0, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
      ctx.globalAlpha = 1.0;
      ctx.beginPath();
      ctx.setLineDash(dash);
      for (let k = 0; k < line.freqs.length; k++) {
        const f = line.freqs[k];
        const fitVal = line.psd0Fit / Math.pow(1.0 + Math.pow(2 * Math.PI * f * line.xiFit, 2), line.hurst + 0.5) + line.noiseFloor;
        const px = mapX(f);
        const py = Math.max(padT, Math.min(padT + ph, mapY(fitVal)));
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.85;
      ctx.stroke();
    });
    ctx.setLineDash([]);
    ctx.fillStyle = cMuted;
    ctx.font = '10px sans-serif';
    ctx.fillText('f [nm⁻¹] → PSD(f) [nm³]', padL + pw - 118, h - 7);
  }

  function renderAllCanvases() {
    renderTracksCanvas();
    renderMorphCanvas();
    renderNrtCanvas();
    renderPsdCanvas();
  }

  function updateReadouts() {
    const sim = state.lastSim;
    if (!sim) return;
    const p = sim.preset;

    $('#val-thickness').textContent = `${sim.hNm} nm`;
    $('#val-width').textContent = `${sim.cadW} nm`;
    $('#val-dose').textContent = `${sim.doseMult.toFixed(1)} × D₈₅`;
    $('#preset-meta').textContent = `${p.formula} · ρ = ${p.rho.toFixed(2)} g/cm³ · a₀ = ${p.a0.toFixed(2)} nm · ${p.siteLabel}`;
    $('#latency-pill').textContent = `${sim.elapsedMs} ms · Seed #${sim.seed}`;

    $('#kpi-sens').innerHTML = `<span class="hil-txt">${sim.nrt.sensRatio.toFixed(1)}×</span> (${sim.nrt.d50HeUc.toFixed(1)} vs ${sim.nrt.d50EUc.toFixed(0)} μC/cm²)`;
    $('#kpi-bs').innerHTML = `<span class="hil-txt">${(sim.tracks.etaHe * 100).toFixed(1)}%</span> vs <span class="ebl-txt">${(sim.tracks.etaE * 100).toFixed(1)}%</span>`;

    const heCd = sim.heLine.cdMean !== null ? `${sim.heLine.cdMean.toFixed(2)} nm` : 'n/a';
    const eCd = sim.eLine.cdMean !== null ? `${sim.eLine.cdMean.toFixed(2)} nm` : 'n/a';
    $('#kpi-cd').innerHTML = `<span class="hil-txt">${heCd}</span> | <span class="ebl-txt">${eCd}</span>`;

    const heLer = sim.heLine.unbiased3s !== null ? `${sim.heLine.unbiased3s.toFixed(2)}` : 'n/a';
    const eLer = sim.eLine.unbiased3s !== null ? `${sim.eLine.unbiased3s.toFixed(2)}` : 'n/a';
    const capRisk = sim.heLine.collapseRisk || sim.eLine.collapseRisk;
    const capTag = capRisk
      ? `<span class="warn-txt">${state.lang === 'zh' ? '毛细风险' : 'CAP. RISK'}</span>`
      : `<span class="ok-txt">${state.lang === 'zh' ? '结构稳定' : 'STABLE'}</span>`;
    $('#kpi-ler').innerHTML = `${heLer} / ${eLer} nm · ${capTag}`;

    $('#morph-badge').textContent = `He⁺ ${sim.heLine.survivalPct}% | e⁻ ${sim.eLine.survivalPct}%`;
    $('#nrt-badge').textContent = `Budget: ${sim.heLine.particlesPerNm.toFixed(1)} vs ${sim.eLine.particlesPerNm.toFixed(0)} /nm`;
    $('#psd-badge').textContent = `ξ: ${sim.heLine.xiFit.toFixed(1)} / ${sim.eLine.xiFit.toFixed(1)} nm`;
    $('#status-summary').textContent = `${p.name} (DOI: ${p.doi}) · h=${sim.hNm}nm · W=${sim.cadW}nm · Float64 Client-Side`;
  }

  function setLanguage(lang) {
    state.lang = lang;
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    $('#btn-lang').textContent = lang === 'zh' ? 'EN' : '中文';
    $$('[data-zh][data-en]').forEach((el) => {
      el.textContent = el.dataset[lang];
    });
    updateReadouts();
  }

  function downloadBlob(filename, mime, content) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1200);
  }

  function exportJSON() {
    const s = state.lastSim;
    if (!s) return;
    const payload = {
      tool: 'HIL-EBL-MC',
      version: '0.1.0',
      license: 'MIT',
      clean_room_literature_doi: s.preset.doi,
      parameters: {
        preset: s.preset.key,
        formula: s.preset.formula,
        film_thickness_nm: s.hNm,
        ebl_energy_keV: s.eblKeV,
        cad_width_nm: s.cadW,
        dose_multiplier_d85: s.doseMult,
        seed: s.seed
      },
      metrics: {
        d50_he_uC_cm2: s.nrt.d50HeUc,
        d50_ebl_uC_cm2: s.nrt.d50EUc,
        d50_sensitivity_ratio: s.nrt.sensRatio,
        si_backscatter_he: s.tracks.etaHe,
        si_backscatter_ebl: s.tracks.etaE,
        hil_cd_nm: s.heLine.cdMean,
        ebl_cd_nm: s.eLine.cdMean,
        hil_unbiased_ler_3s_nm: s.heLine.unbiased3s,
        ebl_unbiased_ler_3s_nm: s.eLine.unbiased3s,
        hil_lambda_cap: s.heLine.lambdaCap,
        ebl_lambda_cap: s.eLine.lambdaCap
      }
    };
    downloadBlob(`hil_ebl_mc_${s.preset.key}_W${s.cadW}nm.json`, 'application/json', JSON.stringify(payload, null, 2));
  }

  function exportCSV() {
    const s = state.lastSim;
    if (!s) return;
    const lines = ['freq_nm_inv,hil_psd_nm3,ebl_psd_nm3'];
    for (let k = 0; k < s.heLine.freqs.length; k++) {
      lines.push(`${s.heLine.freqs[k].toFixed(5)},${s.heLine.psd[k].toExponential(5)},${s.eLine.psd[k].toExponential(5)}`);
    }
    downloadBlob(`hil_ebl_mc_psd_${s.preset.key}_W${s.cadW}nm.csv`, 'text/csv', lines.join('\n') + '\n');
  }

  function exportSVG() {
    const s = state.lastSim;
    if (!s) return;
    const ptsH = s.nrt.dosesUc.map((d, i) => {
      const x = 60 + ((Math.log10(d) + 0.7) / 4.7) * 560;
      const y = 300 - s.nrt.nrtHe[i] * 240;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    const ptsE = s.nrt.dosesUc.map((d, i) => {
      const x = 60 + ((Math.log10(d) + 0.7) / 4.7) * 560;
      const y = 300 - s.nrt.nrtE[i] * 240;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 350" font-family="Arial,sans-serif">
  <rect width="660" height="350" fill="#ffffff"/>
  <text x="60" y="34" font-size="14" font-weight="bold" fill="#19343e">HIL-EBL-MC · 3D Percolation NRT Contrast (${s.preset.name}, h=${s.hNm} nm, Ratio=${s.nrt.sensRatio.toFixed(1)}x)</text>
  <rect x="60" y="60" width="560" height="240" fill="none" stroke="#a9bfc4"/>
  <polyline fill="none" stroke="#c85a17" stroke-width="2.4" points="${ptsH}"/>
  <polyline fill="none" stroke="#205b6d" stroke-width="2.4" stroke-dasharray="6 4" points="${ptsE}"/>
  <text x="74" y="84" font-size="12" fill="#c85a17">He+ 30 keV (D50 = ${s.nrt.d50HeUc.toFixed(2)} uC/cm2)</text>
  <text x="74" y="104" font-size="12" fill="#205b6d">e- ${s.eblKeV} keV (D50 = ${s.nrt.d50EUc.toFixed(1)} uC/cm2)</text>
  <text x="275" y="332" font-size="12" fill="#506872">Flood Exposure Dose D [uC/cm2] (log10 scale 0.2 - 10,000)</text>
</svg>`;
    downloadBlob(`hil_ebl_mc_nrt_${s.preset.key}.svg`, 'image/svg+xml', svg);
  }

  // Event bindings
  $$('#preset-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      $$('#preset-group .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      state.presetKey = btn.dataset.preset;
      runSimulation();
    });
  });

  $$('#beam-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      $$('#beam-group .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      state.eblKeV = Number(btn.dataset.ebl);
      runSimulation();
    });
  });

  $$('#zoom-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      $$('#zoom-group .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      state.zoom = btn.dataset.zoom;
      renderTracksCanvas();
    });
  });

  $('#inp-thickness').addEventListener('input', (e) => {
    state.thicknessNm = Number(e.target.value);
    runSimulation();
  });
  $('#inp-width').addEventListener('input', (e) => {
    state.cadWidthNm = Number(e.target.value);
    runSimulation();
  });
  $('#inp-dose').addEventListener('input', (e) => {
    state.doseMult = Number(e.target.value);
    runSimulation();
  });
  $('#inp-seed').addEventListener('change', (e) => {
    state.seed = Math.max(1, Number(e.target.value) || 20261223);
    runSimulation();
  });
  $('#btn-reseed').addEventListener('click', () => {
    state.seed = (state.seed + 104729) % 99999999;
    $('#inp-seed').value = String(state.seed);
    runSimulation();
  });

  $('#btn-lang').addEventListener('click', () => setLanguage(state.lang === 'zh' ? 'en' : 'zh'));
  $('#btn-theme').addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('hil-ebl-theme', next); } catch {}
    renderAllCanvases();
  });

  $('#btn-json').addEventListener('click', exportJSON);
  $('#btn-csv').addEventListener('click', exportCSV);
  $('#btn-svg').addEventListener('click', exportSVG);

  const refsDialog = $('#refs-dialog');
  $('#btn-refs').addEventListener('click', () => refsDialog.showModal());
  $('#btn-close-refs').addEventListener('click', () => refsDialog.close());
  refsDialog.addEventListener('click', (e) => {
    const r = refsDialog.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) {
      refsDialog.close();
    }
  });

  window.addEventListener('resize', () => renderAllCanvases());

  setLanguage('zh');
  runSimulation();
})();
