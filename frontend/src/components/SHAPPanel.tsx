import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
    ChartBarIcon,
    ShieldCheckIcon,
    ExclamationTriangleIcon,
    InformationCircleIcon,
    ArrowTrendingUpIcon,
    ArrowTrendingDownIcon,
} from '@heroicons/react/24/outline'

interface SHAPFeatures {
    [key: string]: number
}

interface SHAPExplanation {
    features: SHAPFeatures
    anomaly_score: number
    timestamp: string
    explanation: string
}

interface SHAPPanelProps {
    data: any          // full dashboard_data from backend
    defaultClientId?: string
}

// Human-readable feature names
const FEATURE_LABELS: Record<string, string> = {
    weight_mean: 'Weight Mean',
    weight_variance: 'Weight Variance',
    weight_std: 'Weight Std Dev',
    gradient_l2_norm: 'Gradient L2 Norm',
    gradient_l1_norm: 'Gradient L1 Norm',
    layer_norm_mean: 'Layer Norm Mean',
    layer_norm_std: 'Layer Norm Std',
    sparsity_ratio: 'Sparsity Ratio',
    zero_weight_ratio: 'Zero Weight Ratio',
    skewness: 'Weight Skewness',
    kurtosis: 'Weight Kurtosis',
    param_count_ratio: 'Param Count Ratio',
}

const FEATURE_DESCRIPTIONS: Record<string, string> = {
    weight_mean: 'Average value of all model weights',
    weight_variance: 'Spread of weight values — high variance may indicate poisoning',
    weight_std: 'Standard deviation of weight distribution',
    gradient_l2_norm: 'Magnitude of update gradient — very high values signal scaling attacks',
    gradient_l1_norm: 'Sum of absolute gradient values',
    layer_norm_mean: 'Average L2 norm per layer',
    layer_norm_std: 'Layer-to-layer norm variation',
    sparsity_ratio: 'Fraction of near-zero weights',
    zero_weight_ratio: 'Exact zero weights — unusual if too high',
    skewness: 'Asymmetry of weight distribution',
    kurtosis: 'Tail heaviness — high kurtosis may indicate backdoor',
    param_count_ratio: 'Update size relative to global model',
}

function FeatureBar({ name, value, maxAbs }: { name: string; value: number; maxAbs: number }) {
    const isPositive = value >= 0
    const widthPct = Math.min(100, (Math.abs(value) / maxAbs) * 100)
    const color = isPositive ? '#f87171' : '#4ade80'  // red = anomaly driver, green = clean indicator
    const [showTip, setShowTip] = useState(false)

    return (
        <div className="relative group">
            <div
                className="flex items-center gap-3 py-1.5 px-2 rounded-lg cursor-default transition-colors"
                style={{ background: showTip ? 'rgba(255,255,255,0.04)' : 'transparent' }}
                onMouseEnter={() => setShowTip(true)}
                onMouseLeave={() => setShowTip(false)}
            >
                {/* Feature label */}
                <div className="w-36 flex-shrink-0">
                    <p className="text-[11px] font-medium text-slate-300 truncate">{FEATURE_LABELS[name] || name}</p>
                </div>

                {/* Bar */}
                <div className="flex-1 flex items-center gap-1.5">
                    {/* Negative side */}
                    <div className="flex-1 flex justify-end">
                        {!isPositive && (
                            <motion.div
                                className="h-4 rounded-l-full"
                                initial={{ width: 0 }}
                                animate={{ width: `${widthPct}%` }}
                                transition={{ duration: 0.6, ease: 'easeOut' }}
                                style={{ background: color, boxShadow: `0 0 8px ${color}50`, maxWidth: '100%' }}
                            />
                        )}
                    </div>
                    {/* Centre axis */}
                    <div className="w-px h-4 flex-shrink-0" style={{ background: 'rgba(255,255,255,0.15)' }} />
                    {/* Positive side */}
                    <div className="flex-1">
                        {isPositive && (
                            <motion.div
                                className="h-4 rounded-r-full"
                                initial={{ width: 0 }}
                                animate={{ width: `${widthPct}%` }}
                                transition={{ duration: 0.6, ease: 'easeOut' }}
                                style={{ background: color, boxShadow: `0 0 8px ${color}50`, maxWidth: '100%' }}
                            />
                        )}
                    </div>
                </div>

                {/* Value */}
                <div className="w-14 flex-shrink-0 text-right">
                    <span className="text-[11px] font-mono font-semibold" style={{ color }}>
                        {isPositive ? '+' : ''}{value.toFixed(3)}
                    </span>
                </div>

                {/* Direction icon */}
                {isPositive
                    ? <ArrowTrendingUpIcon className="h-3.5 w-3.5 flex-shrink-0" style={{ color: '#f87171' }} />
                    : <ArrowTrendingDownIcon className="h-3.5 w-3.5 flex-shrink-0" style={{ color: '#4ade80' }} />
                }
            </div>

            {/* Tooltip */}
            <AnimatePresence>
                {showTip && (
                    <motion.div
                        initial={{ opacity: 0, y: 4 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0 }}
                        className="absolute left-0 z-50 w-64 p-3 rounded-xl text-xs pointer-events-none"
                        style={{
                            top: '100%',
                            background: '#0d1424',
                            border: '1px solid rgba(255,255,255,0.12)',
                            boxShadow: '0 20px 40px rgba(0,0,0,0.6)',
                        }}
                    >
                        <p className="font-semibold text-slate-200 mb-1">{FEATURE_LABELS[name] || name}</p>
                        <p className="text-slate-400 leading-relaxed">{FEATURE_DESCRIPTIONS[name] || ''}</p>
                        <p className="mt-2 font-mono" style={{ color }}>
                            SHAP value: {isPositive ? '+' : ''}{value.toFixed(4)}
                        </p>
                        <p className="text-slate-500 mt-1">
                            {isPositive
                                ? '▲ Increases anomaly score'
                                : '▼ Decreases anomaly score'}
                        </p>
                    </motion.div>
                )}
            </AnimatePresence>
        </div>
    )
}

export default function SHAPPanel({ data, defaultClientId }: SHAPPanelProps) {
    const clients = data?.clients || {}
    const clientIds = Object.keys(clients)

    // Default to the client with the highest anomaly score
    const getDefaultClient = () => {
        if (defaultClientId && clients[defaultClientId]) return defaultClientId
        return clientIds.sort((a, b) =>
            (clients[b]?.last_anomaly_score || 0) - (clients[a]?.last_anomaly_score || 0)
        )[0] || null
    }

    const [selectedClientId, setSelectedClientId] = useState<string | null>(null)

    useEffect(() => {
        if (!selectedClientId || !clients[selectedClientId]) {
            setSelectedClientId(getDefaultClient())
        }
    }, [clientIds.join(',')])

    const selectedClient = selectedClientId ? clients[selectedClientId] : null
    const shap: SHAPExplanation | null = selectedClient?.shap_explanation || null

    // Sort features by absolute SHAP value (most impactful first)
    const sortedFeatures = shap
        ? Object.entries(shap.features).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
        : []
    const maxAbs = sortedFeatures.length > 0 ? Math.abs(sortedFeatures[0][1]) : 1

    const positiveCount = sortedFeatures.filter(([, v]) => v > 0).length
    const negativeCount = sortedFeatures.filter(([, v]) => v < 0).length

    const getClientTypeConfig = (type: string) => {
        switch (type) {
            case 'malicious': return { color: '#f87171', bg: 'rgba(239,68,68,0.1)', border: 'rgba(239,68,68,0.25)', icon: ExclamationTriangleIcon }
            case 'suspicious': return { color: '#fbbf24', bg: 'rgba(245,158,11,0.1)', border: 'rgba(245,158,11,0.25)', icon: ExclamationTriangleIcon }
            default: return { color: '#4ade80', bg: 'rgba(34,197,94,0.1)', border: 'rgba(34,197,94,0.25)', icon: ShieldCheckIcon }
        }
    }

    return (
        <div className="rounded-2xl overflow-hidden" style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.07)' }}>
            {/* Header */}
            <div className="px-6 pt-5 pb-4" style={{ borderBottom: '1px solid rgba(255,255,255,0.06)' }}>
                <div className="flex items-center justify-between mb-4">
                    <div className="flex items-center gap-2.5">
                        <div className="p-2 rounded-xl" style={{ background: 'rgba(167,139,250,0.12)' }}>
                            <ChartBarIcon className="h-5 w-5 text-neon-400" />
                        </div>
                        <div>
                            <h3 className="text-sm font-semibold text-slate-200">SHAP Anomaly Explanations</h3>
                            <p className="text-[10px] text-slate-500 mt-0.5">Feature attribution via Isolation Forest + SHAP</p>
                        </div>
                    </div>
                    {shap && (
                        <div className="flex items-center gap-3 text-[10px]">
                            <span className="flex items-center gap-1 font-semibold" style={{ color: '#f87171' }}>
                                <ArrowTrendingUpIcon className="h-3 w-3" /> {positiveCount} anomaly drivers
                            </span>
                            <span className="flex items-center gap-1 font-semibold" style={{ color: '#4ade80' }}>
                                <ArrowTrendingDownIcon className="h-3 w-3" /> {negativeCount} clean indicators
                            </span>
                        </div>
                    )}
                </div>

                {/* Client selector */}
                {clientIds.length > 0 ? (
                    <div className="flex flex-wrap gap-2">
                        {clientIds.map(id => {
                            const c = clients[id]
                            const cfg = getClientTypeConfig(c.type)
                            const isSelected = id === selectedClientId
                            return (
                                <motion.button
                                    key={id}
                                    whileHover={{ y: -1 }}
                                    onClick={() => setSelectedClientId(id)}
                                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-[11px] font-semibold transition-all"
                                    style={{
                                        background: isSelected ? cfg.bg : 'rgba(255,255,255,0.04)',
                                        border: `1px solid ${isSelected ? cfg.border : 'rgba(255,255,255,0.08)'}`,
                                        color: isSelected ? cfg.color : '#64748b',
                                        boxShadow: isSelected ? `0 0 12px ${cfg.color}25` : 'none',
                                    }}
                                >
                                    <span className="w-1.5 h-1.5 rounded-full"
                                        style={{ background: c.status === 'active' && !c.quarantined ? '#4ade80' : c.quarantined ? '#fb923c' : '#64748b' }} />
                                    {id}
                                    <span className="opacity-60 font-mono">
                                        {(c.last_anomaly_score * 100).toFixed(0)}%
                                    </span>
                                </motion.button>
                            )
                        })}
                    </div>
                ) : (
                    <p className="text-xs text-slate-500">No clients connected. Start the system to generate SHAP data.</p>
                )}
            </div>

            {/* SHAP explanation body */}
            <div className="p-6">
                {!shap ? (
                    <div className="text-center py-10">
                        <div className="flex justify-center mb-4">
                            <div className="p-4 rounded-2xl" style={{ background: 'rgba(167,139,250,0.08)', border: '1px solid rgba(167,139,250,0.2)' }}>
                                <InformationCircleIcon className="h-10 w-10 text-neon-400" />
                            </div>
                        </div>
                        <h4 className="text-sm font-semibold text-slate-200 mb-1">No SHAP Data Yet</h4>
                        <p className="text-xs text-slate-500 max-w-xs mx-auto">
                            Click <strong className="text-slate-300">Start</strong> on the dashboard to begin federated rounds.
                            SHAP explanations are generated after the first anomaly detection pass.
                        </p>
                    </div>
                ) : (
                    <AnimatePresence mode="wait">
                        <motion.div
                            key={selectedClientId}
                            initial={{ opacity: 0, y: 8 }}
                            animate={{ opacity: 1, y: 0 }}
                            exit={{ opacity: 0 }}
                            transition={{ duration: 0.25 }}
                        >
                            {/* Client summary row */}
                            {selectedClient && (() => {
                                const cfg = getClientTypeConfig(selectedClient.type)
                                const Icon = cfg.icon
                                const score = selectedClient.last_anomaly_score
                                const scoreColor = score > 0.6 ? '#f87171' : score > 0.3 ? '#fbbf24' : '#4ade80'
                                return (
                                    <div className="flex items-center justify-between p-4 rounded-xl mb-6"
                                        style={{ background: cfg.bg, border: `1px solid ${cfg.border}` }}>
                                        <div className="flex items-center gap-3">
                                            <div className="p-2 rounded-lg" style={{ background: `${cfg.color}18` }}>
                                                <Icon className="h-5 w-5" style={{ color: cfg.color }} />
                                            </div>
                                            <div>
                                                <p className="text-sm font-semibold text-slate-100">{selectedClientId}</p>
                                                <p className="text-[10px] text-slate-400 mt-0.5">{shap.explanation}</p>
                                            </div>
                                        </div>
                                        <div className="text-right">
                                            <p className="text-2xl font-bold font-mono" style={{ color: scoreColor }}>
                                                {(score * 100).toFixed(1)}%
                                            </p>
                                            <p className="text-[10px] text-slate-500">Anomaly Score</p>
                                        </div>
                                    </div>
                                )
                            })()}

                            {/* Legend */}
                            <div className="flex items-center gap-4 mb-3 text-[10px] text-slate-500">
                                <span className="flex items-center gap-1.5">
                                    <span className="w-3 h-2 rounded-sm inline-block" style={{ background: '#f87171' }} />
                                    Increases anomaly (red)
                                </span>
                                <span className="flex items-center gap-1.5">
                                    <span className="w-3 h-2 rounded-sm inline-block" style={{ background: '#4ade80' }} />
                                    Decreases anomaly (green)
                                </span>
                                <span className="text-slate-600 ml-auto">Hover for details</span>
                            </div>

                            {/* Axis labels */}
                            <div className="flex items-center text-[9px] text-slate-600 mb-1 px-2">
                                <div className="w-36 flex-shrink-0" />
                                <div className="flex-1 flex">
                                    <div className="flex-1 text-right pr-2">← Reduces risk</div>
                                    <div className="w-px" />
                                    <div className="flex-1 pl-2">Increases risk →</div>
                                </div>
                                <div className="w-14 flex-shrink-0" />
                                <div className="w-3.5 flex-shrink-0" />
                            </div>

                            {/* Feature bars */}
                            <div className="space-y-0.5">
                                {sortedFeatures.map(([name, value], i) => (
                                    <motion.div
                                        key={name}
                                        initial={{ opacity: 0, x: -10 }}
                                        animate={{ opacity: 1, x: 0 }}
                                        transition={{ delay: i * 0.04 }}
                                    >
                                        <FeatureBar name={name} value={value} maxAbs={maxAbs} />
                                    </motion.div>
                                ))}
                            </div>

                            {/* Footer */}
                            <div className="mt-5 pt-4 flex items-center justify-between text-[10px] text-slate-600"
                                style={{ borderTop: '1px solid rgba(255,255,255,0.05)' }}>
                                <span>Algorithm: Isolation Forest + TreeSHAP</span>
                                <span>Updated: {new Date(shap.timestamp).toLocaleTimeString()}</span>
                            </div>
                        </motion.div>
                    </AnimatePresence>
                )}
            </div>
        </div>
    )
}
