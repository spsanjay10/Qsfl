import { useState } from 'react'
import { motion } from 'framer-motion'
import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { z } from 'zod'
import { EyeIcon, EyeSlashIcon, ShieldCheckIcon, LockClosedIcon } from '@heroicons/react/24/outline'
import toast from 'react-hot-toast'

import { useAuth } from '@/hooks/useAuth'
import LoadingSpinner from '@/components/ui/LoadingSpinner'

const loginSchema = z.object({
  email: z.string().email('Please enter a valid email address'),
  password: z.string().min(6, 'Password must be at least 6 characters'),
  rememberMe: z.boolean().optional(),
})

type LoginFormData = z.infer<typeof loginSchema>

const demoCredentials = [
  { role: 'Administrator', email: 'admin@qsfl-caad.com', password: 'admin123', color: '#22d3ee' },
  { role: 'Security Analyst', email: 'security@qsfl-caad.com', password: 'security123', color: '#a78bfa' },
  { role: 'Data Scientist', email: 'researcher@qsfl-caad.com', password: 'research123', color: '#4ade80' },
]

// Animated floating particle
function Particle({ style }: { style: React.CSSProperties }) {
  return (
    <motion.div
      className="absolute rounded-full opacity-20"
      style={style}
      animate={{
        y: [0, -30, 0],
        x: [0, 10, -5, 0],
        opacity: [0.1, 0.3, 0.1],
      }}
      transition={{
        duration: Math.random() * 4 + 4,
        repeat: Infinity,
        ease: 'easeInOut',
        delay: Math.random() * 3,
      }}
    />
  )
}

const particles = [
  { width: 4, height: 4, top: '10%', left: '15%', background: '#06b6d4' },
  { width: 6, height: 6, top: '20%', left: '80%', background: '#8b5cf6' },
  { width: 3, height: 3, top: '60%', left: '10%', background: '#22c55e' },
  { width: 5, height: 5, top: '75%', left: '85%', background: '#06b6d4' },
  { width: 4, height: 4, top: '40%', left: '5%', background: '#8b5cf6' },
  { width: 3, height: 3, top: '85%', left: '50%', background: '#22c55e' },
  { width: 6, height: 6, top: '30%', left: '90%', background: '#f59e0b' },
  { width: 4, height: 4, top: '50%', left: '70%', background: '#06b6d4' },
]

export default function Login() {
  const [showPassword, setShowPassword] = useState(false)
  const [selectedCred, setSelectedCred] = useState<number | null>(null)
  const { login, isLoading } = useAuth()

  const {
    register,
    handleSubmit,
    setValue,
    formState: { errors, isSubmitting },
  } = useForm<LoginFormData>({
    resolver: zodResolver(loginSchema),
    defaultValues: {
      email: 'admin@qsfl-caad.com',
      password: 'admin123',
      rememberMe: false,
    },
  })

  const onSubmit = async (data: LoginFormData) => {
    try {
      await login(data.email, data.password, data.rememberMe)
    } catch {
      // handled by AuthContext
    }
  }

  const fillCredential = (cred: typeof demoCredentials[0], idx: number) => {
    setValue('email', cred.email)
    setValue('password', cred.password)
    setSelectedCred(idx)
    toast.success(`${cred.role} credentials loaded`)
  }

  return (
    <div
      className="min-h-screen flex"
      style={{ background: '#080d1a' }}
    >
      {/* ── Left panel: animated background ── */}
      <div
        className="hidden lg:flex lg:w-1/2 relative overflow-hidden flex-col items-center justify-center p-16"
        style={{
          background: 'linear-gradient(135deg, #06090f 0%, #0a0f1e 50%, #0d1424 100%)',
          borderRight: '1px solid rgba(255,255,255,0.06)',
        }}
      >
        {/* Animated particles */}
        {particles.map((p, i) => (
          <Particle key={i} style={{ width: p.width, height: p.height, top: p.top, left: p.left, background: p.background }} />
        ))}

        {/* Central glow orb */}
        <div
          className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-96 h-96 rounded-full blur-3xl opacity-15"
          style={{ background: 'radial-gradient(circle, #06b6d4, #8b5cf6)' }}
        />

        {/* Grid pattern */}
        <div className="absolute inset-0 bg-grid-pattern opacity-30" />

        {/* Content */}
        <div className="relative text-center space-y-8">
          <motion.div
            initial={{ scale: 0, rotate: -180 }}
            animate={{ scale: 1, rotate: 0 }}
            transition={{ duration: 0.8, type: 'spring', stiffness: 120 }}
            className="flex justify-center"
          >
            <motion.div
              animate={{
                boxShadow: [
                  '0 0 20px rgba(6,182,212,0.3)',
                  '0 0 50px rgba(6,182,212,0.6)',
                  '0 0 20px rgba(6,182,212,0.3)',
                ],
              }}
              transition={{ duration: 3, repeat: Infinity }}
              className="flex h-24 w-24 items-center justify-center rounded-3xl"
              style={{ background: 'linear-gradient(135deg, #0891b2, #7c3aed)' }}
            >
              <ShieldCheckIcon className="h-12 w-12 text-white" />
            </motion.div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.4 }}
          >
            <h1 className="text-4xl font-bold mb-3">
              <span className="gradient-text">QSFL-CAAD</span>
            </h1>
            <p className="text-slate-400 text-lg leading-relaxed max-w-xs mx-auto">
              Quantum-Safe Federated Learning with Anomaly & Attack Detection
            </p>
          </motion.div>

          {/* Feature pills */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.6 }}
            className="flex flex-col gap-3 items-center"
          >
            {[
              { label: 'Post-Quantum Cryptography', color: '#22d3ee' },
              { label: 'AI-Driven Anomaly Detection', color: '#a78bfa' },
              { label: 'Real-time Security Monitoring', color: '#4ade80' },
            ].map((feat, i) => (
              <motion.div
                key={feat.label}
                initial={{ opacity: 0, x: -20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: 0.8 + i * 0.15 }}
                className="flex items-center gap-2.5 px-4 py-2.5 rounded-full"
                style={{
                  background: `${feat.color}10`,
                  border: `1px solid ${feat.color}30`,
                }}
              >
                <div className="w-1.5 h-1.5 rounded-full" style={{ background: feat.color }} />
                <span className="text-sm font-medium text-slate-300">{feat.label}</span>
              </motion.div>
            ))}
          </motion.div>
        </div>
      </div>

      {/* ── Right panel: login form ── */}
      <div className="flex flex-1 items-center justify-center px-6 py-12">
        <motion.div
          initial={{ opacity: 0, x: 40 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.6, type: 'spring' }}
          className="w-full max-w-md space-y-6"
        >
          {/* Mobile logo (hidden on lg) */}
          <div className="flex flex-col items-center lg:hidden mb-8">
            <div
              className="flex h-14 w-14 items-center justify-center rounded-2xl mb-4"
              style={{ background: 'linear-gradient(135deg, #0891b2, #7c3aed)', boxShadow: '0 0 30px rgba(6,182,212,0.4)' }}
            >
              <ShieldCheckIcon className="h-7 w-7 text-white" />
            </div>
            <h1 className="text-2xl font-bold gradient-text">QSFL-CAAD</h1>
          </div>

          {/* Form card */}
          <div
            className="rounded-2xl p-7 relative overflow-hidden"
            style={{
              background: 'rgba(255,255,255,0.04)',
              border: '1px solid rgba(255,255,255,0.09)',
              backdropFilter: 'blur(20px)',
            }}
          >
            {/* Top shimmer line */}
            <div
              className="absolute top-0 left-0 right-0 h-px"
              style={{ background: 'linear-gradient(90deg, transparent, rgba(6,182,212,0.7), transparent)' }}
            />

            <div className="mb-6">
              <div className="flex items-center gap-2 mb-1">
                <LockClosedIcon className="h-4 w-4 text-cyber-400" />
                <h2 className="text-lg font-bold text-white">Secure Access</h2>
              </div>
              <p className="text-xs text-slate-500 ml-6">Sign in with your credentials to continue</p>
            </div>

            <form className="space-y-5" onSubmit={handleSubmit(onSubmit)}>
              {/* Email */}
              <div>
                <label className="block text-xs font-semibold uppercase tracking-widest text-slate-400 mb-2">
                  Email Address
                </label>
                <input
                  {...register('email')}
                  type="email"
                  autoComplete="email"
                  className="input-cyber"
                  placeholder="you@qsfl-caad.com"
                />
                {errors.email && (
                  <p className="mt-1.5 text-xs text-red-400">{errors.email.message}</p>
                )}
              </div>

              {/* Password */}
              <div>
                <label className="block text-xs font-semibold uppercase tracking-widest text-slate-400 mb-2">
                  Password
                </label>
                <div className="relative">
                  <input
                    {...register('password')}
                    type={showPassword ? 'text' : 'password'}
                    autoComplete="current-password"
                    className="input-cyber pr-12"
                    placeholder="••••••••"
                  />
                  <button
                    type="button"
                    className="absolute inset-y-0 right-0 pr-3.5 flex items-center text-slate-500 hover:text-cyber-400 transition-colors"
                    onClick={() => setShowPassword(!showPassword)}
                  >
                    {showPassword ? (
                      <EyeSlashIcon className="h-4.5 w-4.5 h-[18px] w-[18px]" />
                    ) : (
                      <EyeIcon className="h-[18px] w-[18px]" />
                    )}
                  </button>
                </div>
                {errors.password && (
                  <p className="mt-1.5 text-xs text-red-400">{errors.password.message}</p>
                )}
              </div>

              {/* Remember me */}
              <div className="flex items-center justify-between">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    {...register('rememberMe')}
                    type="checkbox"
                    className="rounded border-slate-600 bg-transparent text-cyber-500 focus:ring-cyber-500"
                  />
                  <span className="text-xs text-slate-400">Remember me</span>
                </label>
                <a href="#" className="text-xs text-cyber-400 hover:text-cyber-300 transition-colors">
                  Forgot password?
                </a>
              </div>

              {/* Submit */}
              <motion.button
                type="submit"
                disabled={isSubmitting || isLoading}
                whileHover={{ scale: 1.01 }}
                whileTap={{ scale: 0.99 }}
                className="w-full flex justify-center items-center py-3 px-4 rounded-xl text-sm font-semibold text-white disabled:opacity-50 disabled:cursor-not-allowed transition-all duration-200"
                style={{
                  background: 'linear-gradient(135deg, #0891b2, #7c3aed)',
                  boxShadow: '0 0 20px rgba(6, 182, 212, 0.2)',
                }}
              >
                {isSubmitting || isLoading ? (
                  <>
                    <LoadingSpinner size="sm" />
                    <span className="ml-2">Authenticating...</span>
                  </>
                ) : (
                  'Sign In'
                )}
              </motion.button>
            </form>
          </div>

          {/* Demo credentials */}
          <div
            className="rounded-2xl p-5 relative overflow-hidden"
            style={{
              background: 'rgba(255,255,255,0.02)',
              border: '1px solid rgba(255,255,255,0.06)',
            }}
          >
            <div className="flex items-center gap-2 mb-4">
              <motion.div
                animate={{ scale: [1, 1.3, 1], opacity: [1, 0.5, 1] }}
                transition={{ duration: 2, repeat: Infinity }}
                className="w-1.5 h-1.5 rounded-full"
                style={{ background: '#4ade80' }}
              />
              <h3 className="text-xs font-semibold uppercase tracking-widest text-slate-400">
                Demo Credentials
              </h3>
            </div>

            <div className="space-y-2">
              {demoCredentials.map((cred, i) => (
                <motion.button
                  key={cred.role}
                  type="button"
                  onClick={() => fillCredential(cred, i)}
                  whileHover={{ x: 3 }}
                  whileTap={{ scale: 0.98 }}
                  className="w-full flex items-center justify-between p-3 rounded-xl transition-all duration-200 text-left"
                  style={{
                    background: selectedCred === i ? `${cred.color}10` : 'rgba(255,255,255,0.03)',
                    border: `1px solid ${selectedCred === i ? `${cred.color}30` : 'rgba(255,255,255,0.06)'}`,
                  }}
                >
                  <div className="flex items-center gap-3">
                    <div className="w-2 h-2 rounded-full" style={{ background: cred.color }} />
                    <div>
                      <p className="text-xs font-semibold text-slate-200">{cred.role}</p>
                      <p className="text-[10px] text-slate-500">{cred.email}</p>
                    </div>
                  </div>
                  <span className="font-mono text-[10px] text-slate-600">{cred.password}</span>
                </motion.button>
              ))}
            </div>

            <p className="text-[10px] text-slate-600 mt-3 text-center">
              Click any row to auto-fill credentials
            </p>
          </div>
        </motion.div>
      </div>
    </div>
  )
}