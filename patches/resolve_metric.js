function resolveMetric(item, frame, isCenter) {
  const di = Math.max(0, Math.min(DATES.length - 1, state.dateIdx));
  const isExternalMode = mode === "live";
  const toNumOrNull = (v) => {
    if (v === null || v === undefined || v === "") return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  };
  const hasStaleFlag = (flags) =>
    Array.isArray(flags) &&
    (flags.includes("STALE") || flags.includes("LAG") || flags.includes("CARRIED"));

  if (isCenter) {
    const bm = frame?.benchmark;
    const h = pickHorizon(bm?.horizons, state.horizon);
    if (bm && h) {
      const flags = Array.isArray(bm.flags) ? bm.flags : [];
      const lagBdays = Number(bm.lag_bdays ?? 0);
      if (lagBdays > 0 && !hasStaleFlag(flags)) {
        return {
          isMissing: true,
          rs: null,
          ret: null,
          vol: null,
          flags: [...flags, "STALE_UNFLAGGED"],
          signal: h.signal || "NONE",
          asOf: bm.as_of || frame?.date || "-",
          lagBdays,
          th: CENTER_DEF.th,
          name: bm.name || CENTER_DEF.name
        };
      }
      return {
        isMissing: false,
        rs: 0,
        ret: toNumOrNull(h.ret),
        vol: toNumOrNull(h.vol_ratio) ?? 1.0,
        flags,
        signal: h.signal || "NONE",
        asOf: bm.as_of || frame.date,
        lagBdays,
        th: CENTER_DEF.th,
        name: bm.name || CENTER_DEF.name
      };
    }
    if (isExternalMode) {
      return {
        isMissing: true,
        rs: 0,
        ret: null,
        vol: null,
        flags: ["MISSING"],
        signal: "NONE",
        asOf: frame?.date || "-",
        lagBdays: 0,
        th: CENTER_DEF.th,
        name: CENTER_DEF.name
      };
    }
    const fb = pseudoHorizonEntry(CENTER_DEF, di, state.horizon);
    return { isMissing: false, ...fb, vol: fb.vol_ratio };
  }

  const found = frame?.tiles?.find((t) => t.ticker === item.ticker || t.symbol === item.ticker);
  const h = pickHorizon(found?.horizons, state.horizon);
  if (found && h) {
    const flags = Array.isArray(found.flags) ? found.flags : [];
    const lagBdays = Number(found.lag_bdays ?? 0);
    if (lagBdays > 0 && !hasStaleFlag(flags)) {
      return {
        isMissing: true,
        rs: null,
        ret: null,
        vol: null,
        flags: [...flags, "STALE_UNFLAGGED"],
        signal: h.signal || "NONE",
        asOf: found.as_of || frame?.date || "-",
        lagBdays,
        corr: toNumOrNull(found.corr) ?? item.corr,
        th: toNumOrNull(found.th) ?? item.th,
        src: found.src || item.src,
        name: found.name || item.name
      };
    }
    return {
      isMissing: false,
      rs: toNumOrNull(h.rs),
      ret: toNumOrNull(h.ret),
      vol: toNumOrNull(h.vol_ratio) ?? 1.0,
      flags,
      signal: h.signal || "NONE",
      asOf: found.as_of || frame.date,
      lagBdays,
      corr: toNumOrNull(found.corr) ?? item.corr,
      th: toNumOrNull(found.th) ?? item.th,
      src: found.src || item.src,
      name: found.name || item.name
    };
  }

  if (isExternalMode) {
    return {
      isMissing: true,
      rs: null,
      ret: null,
      vol: null,
      flags: ["MISSING"],
      signal: "NONE",
      asOf: frame?.date || "-",
      lagBdays: 0,
      corr: item.corr,
      th: item.th,
      src: item.src,
      name: item.name
    };
  }

  const fb = pseudoHorizonEntry(item, di, state.horizon);
  return {
    isMissing: false,
    ...fb,
    vol: fb.vol_ratio,
    asOf: frame?.date || DATES[di],
    lagBdays: 0,
    corr: item.corr,
    th: item.th,
    src: item.src,
    name: item.name
  };
}
