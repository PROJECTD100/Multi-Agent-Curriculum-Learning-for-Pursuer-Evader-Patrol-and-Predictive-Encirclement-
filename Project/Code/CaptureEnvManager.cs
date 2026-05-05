using UnityEngine;
using Unity.MLAgents;
using System.Collections.Generic;
using System.Linq;

public class CaptureEnvManager : MonoBehaviour
{
    [Header("Agent References")]
    public List<CaptureAgent> agents;
    public Transform evader;

    [Header("Stage 1 Settings")]
    public bool isStageOne = false;            // 第一阶段开关
    public float mapSize = 95f;               // 地图半径（用于随机出生）
    public float patrolStableTimeRequired = 20f; // 全员稳定在各自象限巡逻所需时长（秒）从15上升到20

    [Header("Stage 2 - Intercept")]
    public float interceptFrontDist = 25f;          // 前方拦截距离
    public float interceptBackDist = -5f;           // 后方追击距离
    public float interceptSideDist = 10f;           // 侧翼距离
    public float surroundCompleteThreshold = 5f;    // 就位判定距离
    public float surroundShrinkSpeed = 2f;          // 包围圈收缩速度
    public float minSurroundRadius = 2f;          // 收缩到多近直接捕获
    public float initialSurroundRadius = 20f;       // 初始包围圈大小
    public float loseSightTimeout = 3f;             // 3秒没有任何智能体看到目标，丢失

    //训练参数
    private SimpleMultiAgentGroup m_AgentGroup;
    public int m_StepCount = 0;
    public int maxStepsPerEpisode = 6000;

    // 决策步同步控制
    private int decisionCountThisStep = 0;
    // 团队巡逻计时（第一阶段）
    private float patrolStableTimer = 0f;
    private float lastTeamEvalTime = 0f;

    // 第二阶段状态
    private float lastSightedTime = -100f;
    private bool globalSpotted = false;
    private Vector3[] currentTargets = new Vector3[4]; //统一管理目标
    private Vector3 evaderVelocity = Vector3.zero;
    private float currentSurroundRadius;
    private bool surroundEstablished = false;


    void Start()
    {
        int count = 0;
        m_AgentGroup = new SimpleMultiAgentGroup();
        foreach (var agent in agents)
        {
            if (agent != null)
            {
                m_AgentGroup.RegisterAgent(agent);
                count++;
            }
            Debug.Log($"[Critical Check] 成功注册了 {count} 个智能体到 POCA 组中。");
        }
        ResetEnvironment();
    }

    void FixedUpdate() // 物理同步更新，更准确
    {
        //第一阶段不开启
        if (!isStageOne)
        {
            UpdateSharedStatus();
            if (globalSpotted)
            {
                UpdateEvaderMovement();
                AssignInterceptTargets();
                CheckSurroundClosure();
            }
            else
            {
                // 未发现时，重置包围圈状态，防止残留
                surroundEstablished = false;
                currentSurroundRadius = initialSurroundRadius;
            }
        }

        m_StepCount++;
        if (m_StepCount >= maxStepsPerEpisode)
        {
            float timeoutReward = isStageOne ? -0.5f : -2.0f;
            ResolveCapture(false, timeoutReward);
        }
    }

    // ---------- 由 Agent 在每个决策步调用，实现组奖励的精确对齐 ----------
    public void OnAgentDecisionStep(CaptureAgent agent)
    {
        // 只统计一次（基于决策步计数器）
        decisionCountThisStep++;
        if (decisionCountThisStep >= agents.Count)
        {
            decisionCountThisStep = 0;
            if (!globalSpotted)
            {
                EvaluateTeamPatrol();
            }
            else
            {
                EvaluateTeamCapture();
            }
        }
    }

    // Agent 上报个人视觉
    public void ReportAgentSighting(CaptureAgent reporter)
    {
        if (isStageOne) return;
        if (reporter.ISeeEvader)
        {
            if (!globalSpotted)
            {
                globalSpotted = true;
                m_AgentGroup.AddGroupReward(2.0f); // 首次发现奖励
            }
            lastSightedTime = Time.time;
        }
        // 忽略没看见的报告
    }

    //更新共享状态
    void UpdateSharedStatus()
    {
        //超时重置
        if (globalSpotted && Time.time - lastSightedTime > loseSightTimeout)
        {
            globalSpotted = false;
        }

        foreach (var agent in agents)
        {
            agent.IsEvaderSpotted = globalSpotted;
            //用于同步逃跑方位置给智能体，但智能体只有在发现时才会获得奖励，所以没有影响。
            agent.SharedEvaderPosition = evader.position;
        }
    }

    // ---------- 获取当前目标点 ----------
    public Vector3 GetCurrentTarget(CaptureAgent agent)
    {
        int index = agents.IndexOf(agent);
        if (index >= 0 && index < currentTargets.Length)
            return currentTargets[index];
        return agent.transform.position;
    }

    // ---------- 逃跑者移动 ----------
    void UpdateEvaderMovement()
    {
        Vector3 previousPos = evader.position;

        // 1. 确定基础逃跑方向（远离最近追捕者）
        Vector3 evadeDir = Vector3.zero;
        float closestDist = float.MaxValue;
        foreach (var agent in agents)
        {
            float d = Vector3.Distance(evader.position, agent.transform.position);
            if (d < closestDist)
            {
                closestDist = d;
                evadeDir = (evader.position - agent.transform.position).normalized;
            }
        }

        // 2. 如果追捕者离得远，就不动，减少不必要移动
        if (closestDist >= 25f)
        {
            evaderVelocity = Vector3.zero;
            return;
        }

        float moveSpeed = 25f;
        float stepDistance = moveSpeed * Time.deltaTime;
        Vector3 desiredPos = evader.position + evadeDir * stepDistance;

        // 3. 检查并修正目标位置，避免穿墙
        Vector3 finalPos = GetEvaderValidPosition(desiredPos, evadeDir, stepDistance);

        // 4. 边界限制（与原来一致）
        float bound = mapSize;
        finalPos.x = Mathf.Clamp(finalPos.x, -bound, bound);
        finalPos.z = Mathf.Clamp(finalPos.z, -bound, bound);

        evader.position = finalPos;
        evaderVelocity = (evader.position - previousPos) / Time.deltaTime;
    }

    // 为逃跑者寻找一个不穿墙的目标位置
    Vector3 GetEvaderValidPosition(Vector3 desiredPos, Vector3 originalDir, float stepDistance)
    {
        const float evaderRadius = 8f; // 根据你的逃跑者碰撞体大小调整

        // 如果期望位置无墙，直接使用
        if (!Physics.CheckSphere(desiredPos, evaderRadius, LayerMask.GetMask("Wall")))
            return desiredPos;

        // 尝试左右微调方向（每次偏转30度，共尝试5个方向）
        float[] angleOffsets = { 30f, -30f, 60f, -60f, 90f, -90f };
        foreach (float angle in angleOffsets)
        {
            Vector3 dir = Quaternion.Euler(0, angle, 0) * originalDir;
            Vector3 candidate = evader.position + dir * stepDistance;
            if (!Physics.CheckSphere(candidate, evaderRadius, LayerMask.GetMask("Wall")))
                return candidate;
        }

        // 如果所有方向都撞墙，尝试更小的步长（半速）
        Vector3 halfStep = evader.position + originalDir * (stepDistance * 0.5f);
        if (!Physics.CheckSphere(halfStep, evaderRadius, LayerMask.GetMask("Wall")))
            return halfStep;

        // 最坏情况：留在原地
        return evader.position;
    }

    // ---------- 预判拦截点分配 ----------
    void AssignInterceptTargets()
    {
        Vector3 escapeDir = evaderVelocity.normalized;
        if (escapeDir.sqrMagnitude < 0.01f) escapeDir = evader.forward;

        Vector3 right = Vector3.Cross(escapeDir, Vector3.up).normalized;
        float scale = currentSurroundRadius / initialSurroundRadius;

        Vector3[] rawPoints = new Vector3[4]
        {
            evader.position + escapeDir * interceptFrontDist * scale,
            evader.position + escapeDir * interceptBackDist * scale,
            evader.position + right * interceptSideDist * scale,
            evader.position - right * interceptSideDist * scale
        };

        List<CaptureAgent> unassigned = new List<CaptureAgent>(agents);
        for (int i = 0; i < rawPoints.Length; i++)
        {
            Vector3 corrected = GetValidTargetPosition(rawPoints[i], evader.position);
            CaptureAgent best = unassigned.OrderBy(a => Vector3.Distance(a.transform.position, corrected)).First();
            int idx = agents.IndexOf(best);
            currentTargets[idx] = corrected;
            unassigned.Remove(best);
        }
    }

    // 可达性修正
    private Vector3 GetValidTargetPosition(Vector3 desiredPos, Vector3 evaderPos)
    {
        float bound = mapSize - 1f;
        Vector3 clamped = new Vector3(Mathf.Clamp(desiredPos.x, -bound, bound), 2f, Mathf.Clamp(desiredPos.z, -bound, bound));

        const float agentRadius = 2.5f;
        if (!Physics.CheckSphere(clamped, agentRadius, LayerMask.GetMask("Wall")))
            return clamped;

        Vector3 dir = (clamped - evaderPos).normalized;
        if (dir.sqrMagnitude < 0.01f) dir = Vector3.back;

        float originalDist = Vector3.Distance(evaderPos, clamped);
        for (float d = originalDist - 2f; d > 1f; d -= 2f)
        {
            Vector3 candidate = evaderPos + dir * d;
            candidate.x = Mathf.Clamp(candidate.x, -bound, bound);
            candidate.z = Mathf.Clamp(candidate.z, -bound, bound);
            candidate.y = 2f;
            if (!Physics.CheckSphere(candidate, agentRadius, LayerMask.GetMask("Wall")))
                return candidate;
        }

        Vector3 fallback = evaderPos + Vector3.back * 3f;
        fallback.x = Mathf.Clamp(fallback.x, -bound, bound);
        fallback.z = Mathf.Clamp(fallback.z, -bound, bound);
        fallback.y = 2f;
        return fallback;
    }

    // 合围收缩与捕获
    void CheckSurroundClosure()
    {
        surroundEstablished = agents.All(a => Vector3.Distance(a.transform.position, GetCurrentTarget(a)) < surroundCompleteThreshold);

        if (surroundEstablished)
        {
            currentSurroundRadius = Mathf.MoveTowards(currentSurroundRadius, minSurroundRadius, surroundShrinkSpeed * Time.deltaTime);
        }
        else
        {
            currentSurroundRadius = initialSurroundRadius;
        }
    }

    // 巡逻目标初始化
    void InitializePatrolTargets()
    {
        for (int i = 0; i < agents.Count; i++)
        {
            Vector2 center2D = GetQuadrantCenter(agents[i].assignedQuadrant);
            currentTargets[i] = new Vector3(center2D.x, 2f, center2D.y);
        }
    }

    /// <summary>
    /// 团队巡逻评估：基于当前的象限占位和稳定时间，给出团队奖励
    /// </summary>
    private void EvaluateTeamPatrol()
    {
        if (globalSpotted) return; // 只在没看到目标时启用

        // 1. 检查是否每个智能体都在自己分配的目标象限内
        bool allCorrect = agents.All(a => GetQuadrant(a.transform.position) == a.assignedQuadrant);

        // 2. 时间差计算（兼容非固定决策间隔）
        float currentTime = Time.time;
        float deltaTime = currentTime - lastTeamEvalTime;
        lastTeamEvalTime = currentTime;

        if (allCorrect)
        {
            // 全员就位，累加稳定时间
            patrolStableTimer += deltaTime;

            if (patrolStableTimer >= patrolStableTimeRequired)
            {
                // 巡逻达标，给予巡逻奖励，如果第一阶段则结束。第二阶段只给奖励。
                if (isStageOne)
                {
                    Debug.Log("巡逻完成");
                    ResolveCapture(true, 2.0f);
                    return;
                }
                else
                {
                    m_AgentGroup.AddGroupReward(0.01f);  // 一次性的巡逻维持大奖
                    patrolStableTimer = 0f;              // 重置计时，可以再次获得
                }
            }
            else
            {
                // 仍在累加计时中，每决策步给予少量团队鼓励，强化维持行为
                m_AgentGroup.AddGroupReward(0.002f);
            }
        }
        else
        {
            // 只要有一人不在正确象限，计时器立即清零
            patrolStableTimer = 0f;
            // 不给予任何团队奖励（或极轻微惩罚，视需求）
        }
    }

    //维持阵型奖励
    void EvaluateTeamCapture()
    {
        if (surroundEstablished)
        {
            m_AgentGroup.AddGroupReward(0.002f);  // 维持阵型奖励
        }
        
    }

    // 重置与结束
    public void ResolveCapture(bool success, float customReward = 1.0f)
    {
        //重置参数
        m_StepCount = 0;
        patrolStableTimer = 0f;
        lastTeamEvalTime = Time.time;
        surroundEstablished = false;
        currentSurroundRadius = initialSurroundRadius;
        globalSpotted = false;
        lastSightedTime = -100f;
        ResetEnvironment();
        if (success)
        {
            Debug.Log("抓捕成功");   
        }
        else
        {
            Debug.Log("超时");  
        }
        m_AgentGroup.AddGroupReward(customReward);
        m_AgentGroup.EndGroupEpisode();
    }

    void ResetEnvironment()
    {
        Debug.Log("开始重置");
        
        evader.position = new Vector3(66, 2f, -94f);
        Vector3[] agents_p = new Vector3[4];
        agents_p[0] = new Vector3(12f, 2f, 75f);
        agents_p[1] = new Vector3(28f, 2f, 86f);
        agents_p[2] = new Vector3(-9f, 2f, 86f);
        agents_p[3] = new Vector3(-20f, 2f, 54f);
        for (int i = 0; i < 4; i++)
        {
            agents[i].transform.position = agents_p[i];
            agents[i].IsEvaderSpotted = false;
            agents[i].SharedEvaderPosition = new Vector3(0f, 2f, 0f);
            agents[i].GetComponent<Rigidbody>().linearVelocity = Vector3.zero;
            agents[i].GetComponent<Rigidbody>().angularVelocity = Vector3.zero;
        }
        
        /*
        // 随机逃跑者位置
        // 逃跑者随机位置（避开障碍物）
        Vector3 evaderPos;
        int safety = 0;
        do
        {
            evaderPos = new Vector3(Random.Range(-mapSize + 2f, mapSize - 2f), 2f, Random.Range(-mapSize + 2f, mapSize - 2f));
            safety++;
        } while (Physics.CheckSphere(evaderPos, 2f, LayerMask.GetMask("Wall")) && safety < 50);
        evader.position = evaderPos;
        evaderVelocity = Vector3.zero;

        //追捕者随机位置
        for (int i = 0; i < 4; i++)
        {
            bool positionValid = false;
            Vector3 randomPos = Vector3.zero;
            int maxAttempts = 20; // 防止陷入死循环
            int attempts = 0;
            while (!positionValid && attempts < maxAttempts)
            {
                // 1. 在 200x200 的地图范围内生成随机坐标 (假设中心是 0,0)
                float randomX = Random.Range(-95f, 95f);
                float randomZ = Random.Range(-95f, 95f);
                randomPos = new Vector3(randomX, 2.0f, randomZ); // Y轴保持一致
                // 2. 检查该位置是否有障碍物
                // 半径设为 Agent 半径(2) + 一点缓冲(0.5)
                Collider[] hitColliders = Physics.OverlapSphere(randomPos, 2.5f);
                bool hitObstacle = false;
                foreach (var col in hitColliders)
                {
                    if (col.CompareTag("Wall") || col.CompareTag("Capture"))
                    {
                        hitObstacle = true;
                        break;
                    }
                }
                if (!hitObstacle)
                {
                    positionValid = true;
                }
                attempts++;
            }
            agents[i].transform.position = randomPos;
            agents[i].IsEvaderSpotted = false;
            agents[i].SharedEvaderPosition = new Vector3(0f, 2f, 0f);
            agents[i].GetComponent<Rigidbody>().linearVelocity = Vector3.zero;
            agents[i].GetComponent<Rigidbody>().angularVelocity = Vector3.zero;
        }
        */
        AssignQuadrantsByProximity();
        InitializePatrolTargets();
    }

    //象限工具函数

    public int GetQuadrant(Vector3 pos)
    {
        if (pos.x >= 0 && pos.z >= 0) return 0;
        if (pos.x < 0 && pos.z >= 0) return 1;
        if (pos.x < 0 && pos.z < 0) return 2;
        return 3;
    }

    public Vector2 GetQuadrantCenter(int quadIndex)
    {
        // 目标巡逻区域的大致中心，用于给 Agent 提供局部坐标导航
        float d = 50f;
        switch (quadIndex)
        {
            case 0: return new Vector2(d, d);
            case 1: return new Vector2(-d, d);
            case 2: return new Vector2(-d, -d);
            case 3: return new Vector2(d, -d);
            default: return Vector2.zero;
        }
    }

    //分配象限
    private void AssignQuadrantsByProximity()
    {
        // 1. 准备待分配的象限列表
        List<int> availableQuadrants = new List<int> { 0, 1, 2, 3 };

        // 2. 准备智能体列表的副本，防止修改原始列表
        List<CaptureAgent> remainingAgents = new List<CaptureAgent>(agents);

        // 3. 为每个象限寻找最近的智能体（贪婪匹配）
        // 先处理象限，确保每个象限都能分到一个智能体
        for (int q = 0; q < 4; q++)
        {
            Vector2 targetPos = GetQuadrantCenter(q);
            Vector3 targetPosV3 = new Vector3(targetPos.x, 2f, targetPos.y);

            CaptureAgent bestAgent = null;
            float minDistance = float.MaxValue;

            // 寻找离当前象限中心最近的剩余智能体
            foreach (var agent in remainingAgents)
            {
                float dist = Vector3.Distance(agent.transform.position, targetPosV3);
                if (dist < minDistance)
                {
                    minDistance = dist;
                    bestAgent = agent;
                }
            }

            // 分配并移除，防止重复分配
            if (bestAgent != null)
            {
                bestAgent.assignedQuadrant = q;
                remainingAgents.Remove(bestAgent);
            }
        }
    }
}
