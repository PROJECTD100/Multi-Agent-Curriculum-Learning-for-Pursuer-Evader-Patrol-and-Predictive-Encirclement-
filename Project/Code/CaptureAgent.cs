using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using System.Collections.Generic;
using UnityEngine;

public class CaptureAgent : Agent
{
    [Header("Move")]
    public float moveSpeed = 25f;
    public float turnSpeed = 120f;

    [Header("Cooperation")]
    //合作参数
    public CaptureEnvManager envManager;
    public int agentID;
    public List<CaptureAgent> teammates;
    public int assignedQuadrant;

    //共享位置及公共是否发现目标，独立是否看到目标
    [HideInInspector] public Vector3 SharedEvaderPosition;
    [HideInInspector] public bool IsEvaderSpotted = false;
    [HideInInspector] public bool ISeeEvader = false;

    //物理参数
    private Rigidbody rb;

    // 巡逻里程奖励相关
    private float distanceAccumulated = 0f;        // 已累积的有效移动距离
    private Vector3 lastValidPosition;             // 上一次记录的位置
    private const float distanceThreshold = 15f;   // 每累积 15 米发放一次奖励
    private const float mileageRewardAmount = 0.2f; // 里程奖励额度

    // 停滞检测变量
    private float idleTimer = 0f;
    private Vector3 idleCheckPosition;
    private const float idleCheckInterval = 1.0f;   // 每秒检查一次
    private const float minDisplacement = 2.5f;     // 1秒内位移小于此值视为停滞

    //射线组件
    private RayPerceptionSensorComponent3D raySensorComponent;

    public override void Initialize()
    {
        rb = GetComponent<Rigidbody>();
        // 确保物理引擎不会干扰旋转，由代码完全控制
        rb.freezeRotation = true;

        // 获取射线组件
        raySensorComponent = GetComponent<RayPerceptionSensorComponent3D>();
    }

    /// <summary>
    /// 每个Episode开始时的初始化
    /// </summary>
    public override void OnEpisodeBegin()
    {
        // 重置共享状态
        rb.linearVelocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;
        // 重置里程累计
        distanceAccumulated = 0f;
        lastValidPosition = transform.position;
        //停滞检测
        idleTimer = 0f;
        idleCheckPosition = transform.position;
        ISeeEvader = false;
        IsEvaderSpotted = false;
        SharedEvaderPosition = new Vector3(0f, 2f, 0f);
    }

    /// <summary>
    /// 收集观测信息
    /// </summary>
    public override void CollectObservations(VectorSensor sensor)
    {
        // 自身信息（位置以及旋转）
        sensor.AddObservation(transform.position.x / 100f);
        sensor.AddObservation(transform.position.z / 100f);
        sensor.AddObservation(transform.rotation.eulerAngles.y / 360f);
        // 当前线速度，帮助神经网络判断是否由于障碍物而减速
        sensor.AddObservation(rb.linearVelocity.x / moveSpeed);
        sensor.AddObservation(rb.linearVelocity.z / moveSpeed);

        // 队友的相对位置 (3个队友 * 2个数值[normalized X,Z] = 6个数值)，围堵需要
        foreach (var mate in teammates)
        {
            Vector3 relativeMatePos = transform.InverseTransformPoint(mate.transform.position);
            sensor.AddObservation(new Vector2(relativeMatePos.x, relativeMatePos.z).normalized);
            sensor.AddObservation(relativeMatePos.magnitude / 200f); // 增加距离观测
        }

        // 使用相对局部坐标,未发现逃犯时以巡逻象限中心作为目标，发现逃犯时以逃犯作为目标，由manager控制。
        /*
        if(!IsEvaderSpotted)
        {
            Vector2 targetCenter = envManager.GetQuadrantCenter(assignedQuadrant);
            Vector3 toTarget = transform.InverseTransformPoint(new Vector3(targetCenter.x, 2f, targetCenter.y));
            sensor.AddObservation(toTarget.normalized); // 提供方向
            sensor.AddObservation(toTarget.magnitude / 200f); // 提供距离感
        }
        else
        {
            Vector2 targetCenter = SharedEvaderPosition;
            Vector3 toTarget = transform.InverseTransformPoint(new Vector3(targetCenter.x, 2f, targetCenter.y));
            sensor.AddObservation(toTarget.normalized);
            sensor.AddObservation(toTarget.magnitude / 200f);
        }
        */
        //此targetPoint并非逃跑方的坐标而是围堵点
        Vector3 targetPoint = envManager.GetCurrentTarget(this);
        Vector3 toTarget = transform.InverseTransformPoint(targetPoint);
        sensor.AddObservation(toTarget.normalized);
        sensor.AddObservation(toTarget.magnitude / 200f);


        //共享视觉信息 (是否观察到目标)，围堵需要
        sensor.AddObservation(IsEvaderSpotted);
        // 注意：RayPerceptionSensorComponent3D 挂载后会自动添加观测值，无需在此手动编写
    }


    /// <summary>
    /// 执行动作
    /// </summary>
    public override void OnActionReceived(ActionBuffers actions)
    {
        //只运行前进和转向，允许慢速倒着走
        float moveInput = actions.ContinuousActions[0]; // 原本是连续值，范围可以 -1~1
        moveInput = Mathf.Clamp(moveInput, -0.3f, 1f);
        float turnInput = actions.ContinuousActions[1];
        transform.Rotate(Vector3.up * turnInput * turnSpeed * Time.deltaTime);
        rb.linearVelocity = transform.forward * moveInput * moveSpeed;


        // 更新个人视觉（基于射线组件）
        UpdatePersonalSight();
        // 上报 Manager
        envManager.ReportAgentSighting(this);

        // 近墙预警
        CheckNearWall();

        // 停滞惩罚
        ApplyIdlePenalty();

        // 根据是否发现逃跑者切换奖励
        if (!IsEvaderSpotted)
        {
            //未发现时巡逻奖励
            ApplyPatrolRewards();
        }
        else
        {
            //发现时围捕奖励
            ApplyCaptureRewards();
        }

        
        
        // 时间惩罚：保持微弱，不要让惩罚盖过上面的引力奖励
        AddReward(-0.00005f);
        // 传给管理器做决策步团队奖励
        envManager.OnAgentDecisionStep(this);
    }

    //视线函数
    private void UpdatePersonalSight()
    {
        ISeeEvader = false;
        if (raySensorComponent == null) return;

        var input = raySensorComponent.GetRayPerceptionInput();
        var output = RayPerceptionSensor.Perceive(input, false);

        foreach (var rayOutput in output.RayOutputs)
        {
            if (rayOutput.HasHit && rayOutput.HitGameObject != null && rayOutput.HitGameObject.CompareTag("Evader"))
            {
                ISeeEvader = true;
                break;
            }
        }
    }


    //奖励逻辑
    // ---------- 巡逻奖励 ----------
    private void ApplyPatrolRewards()
    {
        int myQuad = envManager.GetQuadrant(transform.position);

        if (myQuad == assignedQuadrant)
        {
            float stepDist = Vector3.Distance(transform.position, lastValidPosition);
            // 只累积有效移动（排除微小抖动）
            if (stepDist > 0.1f)
            {
                distanceAccumulated += stepDist;
                // 达到阈值发放里程奖励，并扣除对应累积值
                if (distanceAccumulated >= distanceThreshold)
                {
                    AddReward(mileageRewardAmount);
                    distanceAccumulated -= distanceThreshold;
                }
            }
            // 象限内存在的基础奖励（微弱）
            AddReward(0.0005f);
        }
        else
        {
            AddReward(-0.003f); // 跑错地方或在路上，小额扣分
            lastValidPosition = transform.position;
        }

        lastValidPosition = transform.position;
    }

    // ---------- 围捕奖励 ----------
    private void ApplyCaptureRewards()
    {
        Vector3 myTarget = envManager.GetCurrentTarget(this);
        float distToTarget = Vector3.Distance(transform.position, myTarget);
        // 回用距离惩罚，学习更快
        AddReward(-0.0001f * distToTarget);

        // 靠近逃跑者的奖励加大，鼓励围拢
        float distToEvader = Vector3.Distance(transform.position, SharedEvaderPosition);
        if (distToEvader < 15f)
        {
            AddReward(0.01f * (15f - distToEvader)); // 越近奖励越多
        }
    }

    /// <summary>
    /// 手动操控测试
    /// </summary>
    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var continuousActions = actionsOut.ContinuousActions;
        continuousActions[0] = Input.GetAxisRaw("Vertical");   // W/S
        continuousActions[1] = Input.GetAxisRaw("Horizontal"); // A/D
    }

    // ---------- 辅助函数（靠墙，停滞等） ----------
    private void CheckNearWall()
    {
        //靠近墙就给惩罚
        Collider[] nearbyColliders = Physics.OverlapSphere(transform.position, 2.8f);
        bool nearWall = false;
        foreach (var col in nearbyColliders)
        {
            if (col.CompareTag("Wall"))
            {
                nearWall = true;
                break;
            }
        }

        if (nearWall)
        {
            AddReward(-0.01f); // 贴近墙壁每步扣分
        }
    }

    private void ApplyIdlePenalty()
    {
        //发现目标后维持阵型，不需要停止惩罚
        
        //停滞惩罚，不管在哪个象限都要惩罚
        idleTimer += Time.deltaTime;
        if (idleTimer >= idleCheckInterval)
        {
            float idleDisplacement = Vector3.Distance(transform.position, idleCheckPosition);
            if (idleDisplacement < minDisplacement)
            {
                if (IsEvaderSpotted)
                {
                    AddReward(-0.02f); //轻罚
                }
                else
                {
                    AddReward(-0.08f); // 停滞惩罚，幅度略大于每秒里程奖励的潜在值以压制偷懒
                }
                    
            }
            idleCheckPosition = transform.position;
            idleTimer = 0f;
        }
    }

    /// <summary>
    /// 物理碰撞检测
    /// </summary>
    private void OnCollisionEnter(Collision collision)
    {
        if (collision.gameObject.CompareTag("Evader"))
        {
            // 给捕获者个人奖励（例如 +2.0）
            AddReward(2.0f);
            // 告知 Manager 捕获成功，发放团队大奖
            envManager.ResolveCapture(true, 10.0f);
        }
        else if (collision.gameObject.CompareTag("Wall"))
        {
            // 撞墙惩罚
            AddReward(-0.05f);
        }
    }

    private void OnCollisionStay(Collision collision)
    {
        if (collision.gameObject.CompareTag("Wall"))
        {
            // 每帧扣除一点，确保顶墙的总分一定是负的
            AddReward(-0.01f);
        }
    }
}
